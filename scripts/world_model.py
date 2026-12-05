#!/usr/bin/env python3
# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""WM-1: per-servo recurrent state-space world model trained on recorded telemetry (P4).

Trains the RSSM of foresight/adaptive/world_model.py in PyTorch on the released-packet
streams of (a) the recorded development bench episodes (gain families and healthy, as LE-1)
and (b) the P2 world-model data (continuous gains, per-servo faults, random-excitation arm),
model-selects on held-out episodes, exports the weights for the JAX deployment module, and
scores the gain belief once on the registered test split (seed 13000) against the replayed
RLS and the LE-1 GRU. The confound families of the development split are scored as
out-of-distribution inputs. sigma0 (median sigma_hat on healthy validation ticks) is stored
with the weights; it is the only data-derived constant of the belief-weighted inverse.

Outputs (append-only): <out>/manifest.json, metrics.json, report.md, weights.npz, model.pt.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foresight.adaptive import world_model as WM  # noqa: E402

_le1_spec = importlib.util.spec_from_file_location("learned_estimator", ROOT / "scripts" / "learned_estimator.py")
LE1 = importlib.util.module_from_spec(_le1_spec)
_le1_spec.loader.exec_module(LE1)

GAIN_FAMILIES = LE1.GAIN_FAMILIES
CONFOUND_FAMILIES = LE1.CONFOUND_FAMILIES
PRESETS = LE1.PRESETS
METHODS = LE1.METHODS
F, U = WM.FEATURES, WM.U_DIM


# ------------------------------------------------------------------------------ streams

def tick_stream(z, e, leg_idx, kp, gain_per_servo, latency_max):
    """Per-tick model inputs for one episode: packets folded per tick exactly as the deployment module does.

    Returns x (L, T, F), a (L, T, U) = action features of the *previous* ticks (u_{t-1}, u_{t-2}),
    has (L, T) bool, recon targets r (L, T, 3), labels g (L, T), alive (T,).
    """
    arrival = z["pkt_arrival"][:, e]
    T = arrival.shape[0]
    released, cursor_at = LE1.release_schedule(arrival, latency_max)
    tgt = z["pkt_target"][:, e][:, leg_idx]; pos = z["pkt_position"][:, e][:, leg_idx]
    vel = z["pkt_velocity"][:, e][:, leg_idx]; tor = z["pkt_torque"][:, e][:, leg_idx]
    valid = z["pkt_valid"][:, e][:, leg_idx].astype(bool)
    L = len(leg_idx)
    x = np.zeros((L, T, F), np.float32); r = np.zeros((L, T, 3), np.float32)
    a = np.zeros((L, T, U), np.float32); has = np.zeros((L, T), bool)
    u = np.zeros(L, np.float32); u_prev = np.zeros(L, np.float32)
    last = np.full(L, -1, np.int32)
    c0 = 0
    for t in range(T):
        a[:, t, 0] = u / WM.U_SCALE; a[:, t, 1] = (u - u_prev) / WM.DU_SCALE
        u_acc = u.copy()
        for c in range(c0, cursor_at[t]):          # packets released during tick t, oldest first
            if not released[c]:
                continue
            take = valid[c]
            phi = tgt[c] - pos[c]; y = tor[c] / kp
            x[take, t, 0] = phi[take] / WM.PHI_SCALE; x[take, t, 1] = y[take] / WM.PHI_SCALE
            x[take, t, 2] = 1.0; x[take, t, 3] = 1.0; x[take, t, 5] = vel[c][take] / WM.VEL_SCALE
            r[take, t, 0] = x[take, t, 0]; r[take, t, 1] = x[take, t, 1]; r[take, t, 2] = x[take, t, 5]
            has[take, t] = True
            last[take] = t
            u_acc[take] = tgt[c][take]
        c0 = cursor_at[t]
        gap = np.where(last < 0, 1.0, np.minimum(t - last, WM.GAP_SCALE) / WM.GAP_SCALE)
        x[:, t, 4] = gap
        u_prev, u = u, u_acc
    active = z["gain_true_active"][:, e]                       # (T,)
    g = np.where(active[None, :], gain_per_servo[:, None], 1.0).astype(np.float32)   # (L, T)
    return x, a, has, r, g, z["alive"][:, e].astype(bool)


def load_recorded(root, families, presets, methods, kp, leg_idx, episodes):
    """Recorded bench cells -> list of (key, arrays) with episodes selected."""
    root = Path(root)
    cells = []
    for preset in presets:
        cfg = json.loads((root / preset / "config.json").read_text())
        preset_latency = int(cfg["telemetry"][preset]["latency_max"])
        for fam in families:
            gain = float(cfg["families"][fam]["gain"])
            latency_max = max(preset_latency, int(cfg["families"][fam]["telemetry"]["latency_max"]))
            for method in methods:
                p = root / preset / f"trace_{fam}_{preset}_{method}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                E = z["pkt_position"].shape[1]
                eps = [e for e in range(E) if e in episodes] if episodes is not None else range(E)
                arrs = [tick_stream(z, e, leg_idx, kp[leg_idx], np.full(len(leg_idx), gain, np.float32), latency_max) for e in eps]
                cells.append(((fam, preset, method), stack_streams(arrs), dict(onset=z["onset"][list(eps)], gain=gain, active=z["gain_true_active"][:, list(eps)].T)))
    return cells


def load_p2(root, episodes_rule):
    """P2 world-model data (leg-only traces) -> list of cells; episodes_rule(E) -> indices."""
    root = Path(root)
    if root is None or not (root / "summary.json").exists():
        return []
    man = json.loads((root / "manifest.json").read_text())
    act = json.loads((root / "actuators.json").read_text())
    kp_all = np.asarray(act["kp"], np.float32)
    leg_idx = np.asarray([i for i, m in enumerate(act["leg_mask"]) if m])
    kp = kp_all[leg_idx]
    cells = []
    for p in sorted(root.glob("trace_*.npz")):
        name = p.stem[len("trace_"):]
        preset = next(pr for pr in ("declared_fast", "declared", "exact") if name.startswith(pr))
        arm = name[len(preset) + 1:].rsplit("_b", 1)[0]
        latency_max = int(man["telemetry"][preset]["latency_max"])
        z = np.load(p)
        E = z["pkt_position"].shape[1]
        local = np.arange(len(leg_idx))
        eps = episodes_rule(E)
        if not eps:
            continue
        arrs = [tick_stream(z, e, local, kp, z["gain"][e], latency_max) for e in eps]
        cells.append((("p2", preset, arm, p.stem), stack_streams(arrs), dict(onset=z["onset"][eps], gain=z["gain"][eps], active=z["gain_true_active"][:, eps].T, kind=z["kind"][eps])))
    return cells


def stack_streams(arrs):
    x = np.stack([a[0] for a in arrs]); act = np.stack([a[1] for a in arrs]); has = np.stack([a[2] for a in arrs])
    r = np.stack([a[3] for a in arrs]); g = np.stack([a[4] for a in arrs]); alive = np.stack([a[5] for a in arrs])
    return dict(x=x, a=act, has=has, r=r, g=g, alive=alive)          # (E, L, T, .) and (E, T)


def flatten(cells):
    """Stack cells into (N, Tmax, .) arrays; shorter episodes are zero-padded with alive=False."""
    Tmax = max(s["x"].shape[2] for _, s, _ in cells)
    X, A, H, Rr, G, M = [], [], [], [], [], []
    for _, s, _ in cells:
        E, L, T, _ = s["x"].shape
        pad = lambda v: np.concatenate([v, np.zeros(v.shape[:2] + (Tmax - T,) + v.shape[3:], v.dtype)], 2) if T < Tmax else v
        X.append(pad(s["x"]).reshape(E * L, Tmax, F)); A.append(pad(s["a"]).reshape(E * L, Tmax, U))
        H.append(pad(s["has"]).reshape(E * L, Tmax)); Rr.append(pad(s["r"]).reshape(E * L, Tmax, 3))
        G.append(pad(s["g"]).reshape(E * L, Tmax))
        M.append(pad(np.repeat(s["alive"][:, None, :], L, 1)).reshape(E * L, Tmax))
    return [np.concatenate(v) for v in (X, A, H, Rr, G, M)]


# ------------------------------------------------------------------------------ torch model

def build_model(torch):
    nn = torch.nn

    class RSSM(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRUCell(WM.LATENT + U + F, WM.HIDDEN)
            self.prior = nn.Sequential(nn.Linear(WM.HIDDEN, 64), nn.ReLU(), nn.Linear(64, 2 * WM.LATENT))
            self.post = nn.Sequential(nn.Linear(WM.HIDDEN + F, 64), nn.ReLU(), nn.Linear(64, 2 * WM.LATENT))
            self.dec = nn.Sequential(nn.Linear(WM.HIDDEN + WM.LATENT, 64), nn.ReLU(), nn.Linear(64, 6))
            self.gain = nn.Sequential(nn.Linear(WM.HIDDEN + WM.LATENT, 64), nn.ReLU(), nn.Linear(64, 2))

        @staticmethod
        def gauss(o):
            mu, raw = o.chunk(2, -1)
            return mu, torch.nn.functional.softplus(raw) + 1e-3

        def forward(self, x, a, has, sample=True):
            """x (B,T,F), a (B,T,U), has (B,T) -> dict of per-tick outputs."""
            B, T, _ = x.shape
            h = torch.zeros(B, WM.HIDDEN); z = torch.zeros(B, WM.LATENT)
            outs = {k: [] for k in ("g", "glv", "rec", "reclv", "kl")}
            for t in range(T):
                h = self.gru(torch.cat([z, a[:, t], x[:, t]], -1), h)
                mu_p, sd_p = self.gauss(self.prior(h))
                mu_q, sd_q = self.gauss(self.post(torch.cat([h, x[:, t]], -1)))
                obs = has[:, t][:, None]
                mu = torch.where(obs, mu_q, mu_p); sd = torch.where(obs, sd_q, sd_p)
                z = mu + sd * torch.randn_like(sd) if sample else mu
                kl = (torch.log(sd_p / sd_q) + (sd_q ** 2 + (mu_q - mu_p) ** 2) / (2 * sd_p ** 2) - 0.5).sum(-1)
                hz = torch.cat([h, z], -1)
                d = self.dec(hz); o = self.gain(hz)
                outs["rec"].append(d[..., :3]); outs["reclv"].append(torch.clamp(d[..., 3:], -8.0, 2.0))
                outs["g"].append(WM.G_MIN + (WM.G_MAX - WM.G_MIN) * torch.sigmoid(o[..., 0]))
                outs["glv"].append(torch.clamp(o[..., 1], -8.0, 2.0))
                outs["kl"].append(kl * has[:, t].float())
            return {k: torch.stack(v, 1) for k, v in outs.items()}

    return RSSM


def losses(torch, out, r, has, g, alive, kl_beta=0.1, free_nats=0.0, rec_weight=1.0):
    """Reconstruction is one-step prediction: the decoder output at tick t is scored against the packet of tick t+1."""
    m = alive.float()
    r_next = torch.cat([r[:, 1:], torch.zeros_like(r[:, :1])], 1)
    has_next = torch.cat([has[:, 1:], torch.zeros_like(has[:, :1])], 1).float()
    rec = rec_weight * 0.5 * (out["reclv"] + (out["rec"] - r_next) ** 2 / out["reclv"].exp()).sum(-1) * has_next * m
    kl = kl_beta * torch.clamp(out["kl"], min=free_nats) * m
    gn = 0.5 * (out["glv"] + (out["g"] - g) ** 2 / out["glv"].exp()) * m
    n = m.sum().clamp(min=1.0)
    return rec.sum() / n, kl.sum() / n, gn.sum() / n


def export_weights(model, path, sigma0):
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(path, sigma0=np.float32(sigma0), **sd)


# ------------------------------------------------------------------------------ scoring

def predict(torch, model, s, batch=512):
    """Gain belief at every tick for a stream dict (E, L, T, .) -> g_hat (E, L, T), sigma (E, L, T)."""
    E, L, T, _ = s["x"].shape
    x = torch.from_numpy(s["x"].reshape(E * L, T, F)); a = torch.from_numpy(s["a"].reshape(E * L, T, U))
    has = torch.from_numpy(s["has"].reshape(E * L, T))
    gs, ss = [], []
    with torch.no_grad():
        for i in range(0, E * L, batch):
            out = model(x[i:i + batch], a[i:i + batch], has[i:i + batch], sample=False)
            gs.append(out["g"].numpy()); ss.append(np.exp(0.5 * out["glv"].numpy()))
    return np.concatenate(gs).reshape(E, L, T), np.concatenate(ss).reshape(E, L, T)


def score_cell(est, s, meta):
    cell = {"labels": s["g"], "active": meta["active"], "alive": s["alive"], "onset": meta["onset"]}
    return LE1.score(est, cell)


def jax_check(params, s, kp_leg, latency_max_unused=None):
    """Drive the deployment module with the stream of one cell and compare g_hat with the torch outputs.

    The module folds packets per tick; here every tick with has=True delivers one packet in the last
    release slot and ticks without deliver none, which is the stream tick_stream() built.
    """
    import jax
    import jax.numpy as jp
    from foresight.adaptive import sensing as S
    E, L, T, _ = s["x"].shape
    mod = WM.make(params, np.ones(L, bool), kp_leg, mode="wm_inverse")
    state = mod.init(E, L)
    rls = None                                   # update() does not read the RLS state
    g_out = np.zeros((E, L, T), np.float32)
    x = s["x"]; has = s["has"]; a = s["a"]
    upd = jax.jit(mod.update)
    for t in range(T):
        # reconstruct a packet whose features reproduce x[:, :, t]
        phi = x[:, :, t, 0] * WM.PHI_SCALE; y = x[:, :, t, 1] * WM.PHI_SCALE; vel = x[:, :, t, 5] * WM.VEL_SCALE
        # held target of tick t = u_{t} = a[:, :, t+1, 0] * U_SCALE (a holds u_{t-1}); last tick: hold
        u_t = a[:, :, t + 1, 0] * WM.U_SCALE if t + 1 < T else a[:, :, t, 0] * WM.U_SCALE
        for j in range(WM.RELEASE_PER_STEP):
            deliver = (j == WM.RELEASE_PER_STEP - 1)
            pkt = S.MeasuredPacket(source_step=jp.full((E,), t, jp.int32), arrival_step=jp.full((E,), t, jp.int32),
                                   target_rad=jp.asarray(u_t), position_rad=jp.asarray(u_t - phi),
                                   velocity_rad_s=jp.asarray(vel), torque_nm=jp.asarray(y * kp_leg[None]),
                                   valid=jp.asarray(has[:, :, t]) if deliver else jp.zeros((E, L), bool))
            mask = jp.full((E,), deliver, bool)
            state = upd(state, pkt, mask, rls, jp.int32(t))
        g_out[:, :, t] = np.asarray(state["g_hat"])
    return g_out


# ------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="results/bench_dev_cpu_v1_frozen")
    ap.add_argument("--test", default="results/bench_test_cpu_v1_frozen")
    ap.add_argument("--p2", default=None, help="P2 data directory (results/wm_data_*); optional")
    ap.add_argument("--le1", default="results/learned_estimator_v0/metrics.json")
    ap.add_argument("--out", default="results/wm1_v0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=150.0)
    ap.add_argument("--kl-beta", type=float, default=0.1)
    ap.add_argument("--rec-weight", type=float, default=1.0)
    ap.add_argument("--free-nats", type=float, default=0.0)
    ap.add_argument("--p2-train-max", type=int, default=120, help="cap on training episodes per P2 cell (bounds epoch time and memory)")
    ap.add_argument("--p2-val", type=int, default=26, help="validation episodes per P2 cell (the last ones)")
    ap.add_argument("--dry-run", action="store_true", help="tiny subset, 1 epoch, no test scoring")
    args = ap.parse_args()
    import torch
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(args.threads)
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    act = json.loads((Path(args.dev) / "declared" / "actuators.json").read_text())
    kp = np.asarray(act["kp"], np.float32)
    leg_idx = np.asarray([i for i, m in enumerate(act["leg_mask"]) if m])
    manifest = {"experiment": "WM-1 per-servo RSSM world model on recorded telemetry", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "inputs": {"dev": args.dev, "test": args.test, "p2": args.p2, "le1": args.le1}, "args": vars(args),
                "model": {"hidden": WM.HIDDEN, "latent": WM.LATENT, "features": F, "action_dim": U,
                          "deterministic_path": "GRU([z_prev, a_prev, x_t]) - the packet enters the state directly; imagination feeds no-packet features"},
                "loss": f"{args.rec_weight} * one-step prediction NLL of the next packet (phi, y, vel) + {args.kl_beta} * KL(posterior || prior) (free nats {args.free_nats}) + gain Gaussian NLL",
                "source_commit": LE1.git_rev(ROOT), "torch": torch.__version__, "numpy": np.__version__}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("manifest written:", out / "manifest.json", flush=True)

    fams = GAIN_FAMILIES[:2] if args.dry_run else GAIN_FAMILIES
    presets = PRESETS[-1:] if args.dry_run else PRESETS
    methods = METHODS[:1] if args.dry_run else METHODS
    print("loading recorded traces ...", flush=True)
    train_cells = load_recorded(args.dev, fams, presets, methods, kp, leg_idx, episodes=set(range(0, 6)))
    val_cells = load_recorded(args.dev, fams, presets, methods, kp, leg_idx, episodes=set(range(6, 8)))
    p2_train = p2_val = []
    if args.p2:
        n_val = args.p2_val
        cap = args.p2_train_max
        rule_tr = (lambda E: list(range(0, max(E // 2, 1)))) if args.dry_run else (lambda E: list(range(0, min(max(E - n_val, 1), cap))))
        rule_va = (lambda E: list(range(max(E // 2, 1), E))) if args.dry_run else (lambda E: list(range(max(E - n_val, 1), E)))
        p2_train = load_p2(Path(args.p2), rule_tr); p2_val = load_p2(Path(args.p2), rule_va)
    print(f"  recorded train cells {len(train_cells)}, val cells {len(val_cells)}; P2 train cells {len(p2_train)}, val {len(p2_val)}", flush=True)
    Xtr, Atr, Htr, Rtr, Gtr, Mtr = [torch.from_numpy(v) for v in flatten(train_cells + p2_train)]
    Xva, Ava, Hva, Rva, Gva, Mva = [torch.from_numpy(v) for v in flatten(val_cells + p2_val)]
    del train_cells, p2_train                      # the training streams live in the tensors now
    import gc; gc.collect()
    print(f"train sequences {Xtr.shape[0]} x {Xtr.shape[1]} ticks; validation {Xva.shape[0]}", flush=True)

    model = build_model(torch)()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, hist = math.inf, None, []
    n = Xtr.shape[0]
    epochs = 1 if args.dry_run else args.epochs
    for ep in range(epochs):
        if (time.time() - t0) / 60 > args.max_minutes:
            print("minute ceiling reached; stopping training early", flush=True); break
        model.train(); perm = torch.randperm(n); tot = np.zeros(3)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            o = model(Xtr[idx], Atr[idx], Htr[idx], sample=True)
            rec, kl, gn = losses(torch, o, Rtr[idx], Htr[idx], Gtr[idx], Mtr[idx], args.kl_beta, args.free_nats, args.rec_weight)
            loss = rec + kl + gn
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
            tot += np.array([float(rec), float(kl), float(gn)]) * len(idx)
            if (time.time() - t0) / 60 > args.max_minutes:
                break
        model.eval()
        with torch.no_grad():
            vals = np.zeros(3); cnt = 0; abs_err = 0.0
            for i in range(0, Xva.shape[0], 512):
                o = model(Xva[i:i + 512], Ava[i:i + 512], Hva[i:i + 512], sample=False)
                rec, kl, gn = losses(torch, o, Rva[i:i + 512], Hva[i:i + 512], Gva[i:i + 512], Mva[i:i + 512], args.kl_beta, args.free_nats, args.rec_weight)
                k = int(Mva[i:i + 512].sum()); vals += np.array([float(rec), float(kl), float(gn)]) * k; cnt += k
                abs_err += float((torch.abs(o["g"] - Gva[i:i + 512]) * Mva[i:i + 512].float()).sum())
            vals /= max(cnt, 1); va = float(vals.sum()); va_abs = abs_err / max(cnt, 1)
        hist.append({"epoch": ep, "train_rec_kl_gain": (tot / n).tolist(), "val_rec_kl_gain": vals.tolist(), "val_total": va,
                     "val_abs_err": va_abs, "elapsed_s": time.time() - t0})
        print(f"epoch {ep}: train rec/kl/gain {tot[0] / n:.3f}/{tot[1] / n:.3f}/{tot[2] / n:.3f}  val {vals[0]:.3f}/{vals[1]:.3f}/{vals[2]:.3f} |g err| {va_abs:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if va < best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, out / "model.pt")

    # sigma0: median sigma_hat over healthy validation ticks (alive, fault not active)
    sig = []
    for key, s, meta in val_cells + p2_val:
        g_hat, sigma = predict(torch, model, s)
        healthy = (~meta["active"][:, None, :]) & s["alive"][:, None, :]
        sig.append(sigma[np.broadcast_to(healthy, sigma.shape)])
    sigma0 = float(np.median(np.concatenate(sig)))
    export_weights(model, out / "weights.npz", sigma0)
    print(f"sigma0 (median healthy validation sigma_hat) = {sigma0:.4f}; weights -> {out / 'weights.npz'}", flush=True)

    # JAX deployment check on one validation cell
    params = WM.load_params(out / "weights.npz")
    key, s, meta = val_cells[0]
    g_jax = jax_check(params, {k: v[:2] for k, v in s.items()}, kp[leg_idx])
    g_torch, _ = predict(torch, model, {k: v[:2] for k, v in s.items()})
    jax_diff = float(np.abs(g_jax - g_torch).max())
    print(f"JAX deployment check on {key}: max |g_hat(jax) - g_hat(torch)| = {jax_diff:.2e}", flush=True)

    metrics = {"histories": hist, "sigma0": sigma0, "jax_check": {"cell": "|".join(key), "max_abs_diff": jax_diff}, "test": {}, "dev_confounds": {}, "calibration": {}}
    if not args.dry_run:
        le1 = json.loads(Path(args.le1).read_text()) if Path(args.le1).exists() else {}
        test_cells = load_recorded(args.test, GAIN_FAMILIES[:4], PRESETS, METHODS, kp, leg_idx, episodes=None)
        conf_cells = load_recorded(args.dev, CONFOUND_FAMILIES, PRESETS, METHODS, kp, leg_idx, episodes=None)
        sig_all, err_all = [], []
        for split, cells in (("test", test_cells), ("dev_confounds", conf_cells)):
            for key, s, meta in cells:
                g_hat, sigma = predict(torch, model, s)
                row = {"wm": score_cell(g_hat, s, meta)}
                ref = le1.get(split, {}).get("|".join(key))
                if ref:
                    row["rls"] = ref.get("rls"); row["le1_gru"] = ref.get("gru")
                metrics[split]["|".join(key)] = row
                if split == "test":
                    alive = np.broadcast_to(s["alive"][:, None, :], sigma.shape)
                    sig_all.append(sigma[alive]); err_all.append(np.abs(g_hat - s["g"])[alive])
        sg = np.concatenate(sig_all); er = np.concatenate(err_all)
        edges = np.quantile(sg, [0, .25, .5, .75, 1.0])
        metrics["calibration"]["wm"] = {"bins": [{"sigma_lo": float(lo), "sigma_hi": float(hi), "mean_abs_err": float(er[(sg >= lo) & (sg <= hi)].mean()), "n": int(((sg >= lo) & (sg <= hi)).sum())} for lo, hi in zip(edges[:-1], edges[1:])],
                                        "spearman": float(LE1.spearman(sg, er))}
        agg = {}
        for key, row in metrics["test"].items():
            fam, preset, _ = key.split("|")
            for name, m in row.items():
                if m and m.get("fault_abs_err") is not None:
                    agg.setdefault(f"{fam}|{preset}", {}).setdefault(name, []).append(m["fault_abs_err"])
        metrics["test_by_family_preset"] = {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in agg.items()}
        if p2_val:
            p2m = {}
            for key, s, meta in p2_val:
                g_hat, sigma = predict(torch, model, s)
                p2m["|".join(key[1:3])] = score_cell(g_hat, s, meta)
            metrics["p2_validation"] = p2m
    metrics["elapsed_minutes"] = (time.time() - t0) / 60
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    write_report(out, metrics, manifest)
    print(f"done in {metrics['elapsed_minutes']:.1f} min -> {out}", flush=True)


def write_report(out, metrics, manifest):
    lines = ["# WM-1: per-servo RSSM world model (P4)", "", f"Source commit {manifest['source_commit']}; sigma0 = {metrics['sigma0']:.4f}; "
             f"JAX deployment check max |diff| = {metrics['jax_check']['max_abs_diff']:.2e}.", ""]
    if metrics.get("test_by_family_preset"):
        lines += ["## Test split (seed 13000): mean |g_hat - g| on fault ticks, by family and preset", "", "| family | preset | WM | LE-1 GRU | RLS |", "|---|---|---|---|---|"]
        for k, d in sorted(metrics["test_by_family_preset"].items()):
            fam, preset = k.split("|")
            f = lambda n: f"{d[n]:.3f}" if n in d else "-"
            lines.append(f"| {fam} | {preset} | {f('wm')} | {f('le1_gru')} | {f('rls')} |")
        lines.append("")
    if metrics.get("calibration"):
        c = metrics["calibration"]["wm"]
        lines += [f"Calibration (test): Spearman(sigma_hat, |err|) = {c['spearman']:.2f}; quartile mean |err| " + ", ".join(f"{b['mean_abs_err']:.3f}" for b in c["bins"]), ""]
    if metrics.get("p2_validation"):
        lines += ["## P2 validation episodes (continuous gains): mean |g_hat - g| on fault ticks", ""]
        for k, m in sorted(metrics["p2_validation"].items()):
            lines.append(f"- {k}: {m['fault_abs_err']:.3f} (healthy dev {m['healthy_abs_dev']:.3f}, settle median {m.get('settle_median_ticks')})")
        lines.append("")
    lines += ["## Training", ""] + [f"- epoch {h['epoch']}: val rec/kl/gain {h['val_rec_kl_gain'][0]:.3f}/{h['val_rec_kl_gain'][1]:.3f}/{h['val_rec_kl_gain'][2]:.3f}, |g err| {h['val_abs_err']:.4f}" for h in metrics["histories"]]
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
