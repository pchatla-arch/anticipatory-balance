#!/usr/bin/env python3
# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""Learned gain estimators versus RLS on the recorded bench telemetry (post-paper experiment LE-1).

Every bench episode recorded the measured packet captured at each control step (target,
encoder position, velocity, effort, validity, arrival step). This script replays the
delivery queue of the bench on those packets, so each estimator sees exactly the released
packet stream the frozen RLS saw, and compares four estimators of the per-servo gain:

  rls          the bench's scalar RLS (replayed in numpy; checked bitwise-close against the
               g_hat the bench logged on the estimated_inverse traces)
  mlp          an MLP on a causal window of the last K released packets
  gru          a GRU over the released packet stream
  transformer  a causal Transformer encoder over the released packet stream

The learned estimators are trained in PyTorch on the development-split traces of the gain
families and the healthy family, model-selected on held-out development episodes, and scored
once on the registered test-split traces (seed 13000). The confound families of the development
split (sensor scale, sensor bias, damping, stale telemetry) are scored as out-of-distribution
inputs. Each learned model also outputs a log-variance head, giving a per-step confidence.

Outputs go to results/learned_estimator_v0/ (append-only): manifest.json, metrics.json,
report.md and figures.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

GAIN_FAMILIES = ("gain_085", "gain_070", "gain_055", "gain_070_return", "healthy")
CONFOUND_FAMILIES = ("sensor_scale_080", "sensor_bias", "damping_x3", "stale_telemetry")
PRESETS = ("exact", "declared_fast", "declared")
METHODS = ("none", "oracle", "estimated_inverse", "heuristic_gate")
DROPPED = 2 ** 30
RELEASE_PER_STEP = 3
FEATURES = 6                     # phi, y, released, valid, gap, velocity
PHI_SCALE, VEL_SCALE, GAP_SCALE = 0.1, 5.0, 10.0
G_MIN, G_MAX = 0.2, 1.5
SETTLE_TOL, SETTLE_RUN = 0.05, 10


# ------------------------------------------------------------------------------ data

def release_schedule(arrival, latency_max):
    """Replay the bench's in-order delivery queue for one episode.

    arrival: (T,) arrival step of the packet captured at each step (DROPPED when dropped).
    Returns released (T,) bool and cursor_at (T,) int: packets released by the end of tick t.
    """
    T = arrival.shape[0]
    released = np.zeros(T, bool)
    cursor_at = np.zeros(T, np.int32)
    c = 0
    for t in range(T):
        for _ in range(RELEASE_PER_STEP):
            if c > t:
                break
            if arrival[c] <= t:
                released[c] = True
                c += 1
            elif c <= t - latency_max - 1:
                c += 1                      # declared lost
            else:
                break
        cursor_at[t] = c
    return released, cursor_at


def load_cell(path, gain, kp, leg_idx, latency_max):
    """One trace file -> per (episode, leg servo) sequences and tick-aligned labels."""
    z = np.load(path)
    T, E, _ = z["pkt_position"].shape
    phi = (z["pkt_target"] - z["pkt_position"])[:, :, leg_idx]           # (T, E, L)
    y = z["pkt_torque"][:, :, leg_idx] / kp[leg_idx][None, None, :]
    vel = z["pkt_velocity"][:, :, leg_idx]
    valid = z["pkt_valid"][:, :, leg_idx].astype(np.float32)
    active = z["gain_true_active"]                                        # (T, E)
    alive = z["alive"]                                                    # (T, E) observed
    g_true = np.where(active, gain, 1.0).astype(np.float32)               # (T, E)
    feats = np.zeros((E, len(leg_idx), T, FEATURES), np.float32)
    labels = np.zeros((E, len(leg_idx), T), np.float32)
    masks = np.zeros((E, len(leg_idx), T), bool)
    cursors = np.zeros((E, T), np.int32)
    rel = np.zeros((E, T), bool)
    for e in range(E):
        released, cursor_at = release_schedule(z["pkt_arrival"][:, e], latency_max)
        rel[e] = released
        cursors[e] = cursor_at
        gap = np.zeros(T, np.float32)
        last = -1
        for s in range(T):
            gap[s] = min(s - last, GAP_SCALE) if last >= 0 else GAP_SCALE
            if released[s]:
                last = s
        r = released.astype(np.float32)
        feats[e, :, :, 0] = (phi[:, e, :] / PHI_SCALE * r[:, None]).T
        feats[e, :, :, 1] = (y[:, e, :] / PHI_SCALE * r[:, None]).T
        feats[e, :, :, 2] = r[None, :]
        feats[e, :, :, 3] = (valid[:, e, :] * r[:, None]).T
        feats[e, :, :, 4] = (gap / GAP_SCALE)[None, :]
        feats[e, :, :, 5] = (vel[:, e, :] / VEL_SCALE * r[:, None]).T
        labels[e] = g_true[:, e][None, :]
        masks[e] = alive[:, e][None, :]
    return dict(feats=feats, labels=labels, masks=masks, cursors=cursors, released=rel,
                active=active.T.copy(), alive=alive.T.copy(), onset=z["onset"], ret=z["ret"],
                phi=np.transpose(phi, (1, 2, 0)), y=np.transpose(y, (1, 2, 0)),
                valid=np.transpose(valid, (1, 2, 0)) > 0.5,
                z=np.transpose(z["pkt_target"][:, :, leg_idx], (1, 2, 0)),
                q=np.transpose(z["pkt_position"][:, :, leg_idx], (1, 2, 0)),
                reason=np.transpose(z["reason"][:, :, leg_idx], (1, 2, 0)),
                g_hat_logged=np.transpose(z["g_hat"][:, :, leg_idx], (1, 2, 0)))


def load_split(root, families, presets, methods, kp, leg_idx):
    root = Path(root)
    cells = {}
    for preset in presets:
        cfg = json.loads((root / preset / "config.json").read_text())
        preset_latency = int(cfg["telemetry"][preset]["latency_max"])
        for fam in families:
            gain = float(cfg["families"][fam]["gain"])
            # The bench combines the family's own channel with the preset: latency is the maximum of the two
            # (stale_telemetry carries 5-10 steps of its own).
            latency_max = max(preset_latency, int(cfg["families"][fam]["telemetry"]["latency_max"]))
            for method in methods:
                p = root / preset / f"trace_{fam}_{preset}_{method}.npz"
                if not p.exists():
                    continue
                cell = load_cell(p, gain, kp, leg_idx, latency_max)
                cell.update(gain=gain, family=fam, preset=preset, method=method, latency_max=latency_max,
                            rls=cfg["rls"])
                cells[(fam, preset, method)] = cell
    return cells


# ------------------------------------------------------------------------------ RLS replay

def rls_replay(cell):
    """Scalar RLS of the bench on the released packets; returns per-packet estimates (E, L, T)."""
    cfg = cell["rls"]
    lam, p0, g0 = cfg["forgetting"], cfg["initial_cov"], cfg["prior_gain"]
    gmin, gmax, floor = cfg["gain_min"], cfg["gain_max"], cfg["min_excitation_rad"]
    E, L, T = cell["labels"].shape
    out = np.zeros((E, L, T), np.float32)
    for e in range(E):
        g = np.full(L, g0, np.float64)
        P = np.full(L, p0, np.float64)
        for s in range(T):
            if cell["released"][e, s]:
                phi = cell["phi"][e, :, s].astype(np.float64)
                yy = cell["y"][e, :, s].astype(np.float64)
                use = cell["valid"][e, :, s] & (np.abs(phi) >= floor)
                denom = lam + phi * phi * P
                k = P * phi / denom
                g_new = np.clip(g + k * (yy - g * phi), gmin, gmax)
                P_new = (P - k * phi * P) / lam
                g = np.where(use, g_new, g)
                P = np.where(use, P_new, P)
            out[e, :, s] = g
    return out


def tick_aligned(per_packet, cursors):
    """Estimate available at decision tick t = output after the last packet released by t."""
    E, L, T = per_packet.shape
    out = np.ones((E, L, T), np.float32)
    for e in range(E):
        for t in range(T):
            c = cursors[e, t]
            out[e, :, t] = per_packet[e, :, c - 1] if c > 0 else 1.0
    return out


# ------------------------------------------------------------------------------ models

def build_models(torch, window):
    nn = torch.nn

    class Head(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lin = nn.Linear(d, 2)

        def forward(self, h):
            o = self.lin(h)
            g = G_MIN + (G_MAX - G_MIN) * torch.sigmoid(o[..., 0])
            logvar = torch.clamp(o[..., 1], -8.0, 2.0)
            return g, logvar

    class MLPWindow(nn.Module):
        def __init__(self, k=window, d=128):
            super().__init__()
            self.k = k
            self.net = nn.Sequential(nn.Linear(k * FEATURES, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
            self.head = Head(d)

        def forward(self, x):                       # x: (B, T, F)
            B, T, F = x.shape
            pad = torch.zeros(B, self.k - 1, F, dtype=x.dtype)
            xp = torch.cat([pad, x], 1)             # (B, T+k-1, F)
            win = xp.unfold(1, self.k, 1)           # (B, T, F, k)
            win = win.permute(0, 1, 3, 2).reshape(B, T, self.k * F)
            return self.head(self.net(win))

    class GRUModel(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.gru = nn.GRU(FEATURES, d, batch_first=True)
            self.head = Head(d)

        def forward(self, x):
            h, _ = self.gru(x)
            return self.head(h)

    class CausalTransformer(nn.Module):
        def __init__(self, d=64, heads=4, layers=2, max_len=512):
            super().__init__()
            self.inp = nn.Linear(FEATURES, d)
            self.pos = nn.Embedding(max_len, d)
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=128, dropout=0.0, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            self.head = Head(d)

        def forward(self, x):
            B, T, _ = x.shape
            h = self.inp(x) + self.pos(torch.arange(T))[None]
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
            h = self.enc(h, mask=mask, is_causal=True)
            return self.head(h)

    return {"mlp": MLPWindow, "gru": GRUModel, "transformer": CausalTransformer}


def nll(g, logvar, target, mask):
    err2 = (g - target) ** 2
    loss = 0.5 * (logvar + err2 / logvar.exp())
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


# ------------------------------------------------------------------------------ metrics

def score(est, cell):
    """Tick-aligned metrics for one cell; est (E, L, T) at decision ticks."""
    g = cell["labels"]
    active = np.broadcast_to(cell["active"][:, None, :], est.shape)
    alive = np.broadcast_to(cell["alive"][:, None, :], est.shape)
    fault = active & alive
    healthy = (~active) & alive
    err = np.abs(est - g)
    out = {
        "fault_abs_err": float(err[fault].mean()) if fault.any() else None,
        "healthy_abs_dev": float(np.abs(est - 1.0)[healthy].mean()) if healthy.any() else None,
        "fault_steps": int(fault.sum()), "healthy_steps": int(healthy.sum()),
    }
    E, L, T = est.shape
    settle = []
    for e in range(E):
        on = int(cell["onset"][e])
        if not cell["active"][e].any():
            continue
        for j in range(L):
            ok = (err[e, j] < SETTLE_TOL) & cell["active"][e]
            found = None
            for t in range(on, T - SETTLE_RUN):
                if not cell["alive"][e, t]:
                    break
                if ok[t:t + SETTLE_RUN].all():
                    found = t - on
                    break
            settle.append(found if found is not None else np.inf)
    if settle:
        s = np.asarray(settle, float)
        out["settle_median_ticks"] = float(np.median(s)) if np.isfinite(np.median(s)) else None
        out["settle_never_frac"] = float(np.mean(~np.isfinite(s)))
    return out


def error_curve(est, cell, horizon=150):
    """Mean |error| versus ticks since onset over servo-episodes that are alive."""
    E, L, T = est.shape
    acc = np.zeros(horizon)
    cnt = np.zeros(horizon)
    for e in range(E):
        on = int(cell["onset"][e])
        for k in range(horizon):
            t = on + k
            if t >= T or not cell["alive"][e, t]:
                break
            acc[k] += np.abs(est[e, :, t] - cell["labels"][e, :, t]).sum()
            cnt[k] += L
    return acc / np.maximum(cnt, 1), cnt


# ------------------------------------------------------------------------------ main

def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="results/bench_dev_cpu_v1_frozen")
    ap.add_argument("--test", default="results/bench_test_cpu_v1_frozen")
    ap.add_argument("--out", default="results/learned_estimator_v0")
    ap.add_argument("--epochs", default="mlp=10,gru=14,transformer=10")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    args = ap.parse_args()
    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    act = json.loads((Path(args.dev) / "declared" / "actuators.json").read_text())
    kp = np.asarray(act["kp"], np.float32)
    leg_idx = np.asarray([i for i, m in enumerate(act["leg_mask"]) if m])
    names = [act["names"][i] for i in leg_idx]

    print("loading traces ...", flush=True)
    dev_gain = load_split(args.dev, GAIN_FAMILIES, PRESETS, METHODS, kp, leg_idx)
    dev_conf = load_split(args.dev, CONFOUND_FAMILIES, PRESETS, METHODS, kp, leg_idx)
    test = load_split(args.test, GAIN_FAMILIES[:4], PRESETS, METHODS, kp, leg_idx)
    print(f"  dev gain cells {len(dev_gain)}, dev confound cells {len(dev_conf)}, test cells {len(test)}", flush=True)

    # RLS replay check against the bench's logged g_hat (estimated_inverse traces log the live estimate).
    checks = []
    for key, cell in list(dev_gain.items()) + list(test.items()):
        if key[2] != "estimated_inverse":
            continue
        rep = tick_aligned(rls_replay(cell), cell["cursors"])
        alive = cell["alive"][:, None, :].repeat(len(leg_idx), 1)
        diff = np.abs(rep - cell["g_hat_logged"])[alive]
        checks.append(float(diff.max()))
    rls_check = {"cells": len(checks), "max_abs_diff_vs_logged": max(checks)}
    print(f"RLS replay check: {rls_check}", flush=True)

    # Training tensors: dev gain cells, episodes 0-5 train, 6-7 validation.
    def stack(cells, episodes):
        X, Y, M = [], [], []
        for cell in cells.values():
            f, l, m = cell["feats"][episodes], cell["labels"][episodes], cell["masks"][episodes]
            E, L, T, F = f.shape
            X.append(f.reshape(E * L, T, F)); Y.append(l.reshape(E * L, T)); M.append(m.reshape(E * L, T))
        return (torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y)),
                torch.from_numpy(np.concatenate(M).astype(np.float32)))

    Xtr, Ytr, Mtr = stack(dev_gain, slice(0, 6))
    Xva, Yva, Mva = stack(dev_gain, slice(6, 8))
    print(f"train sequences {Xtr.shape[0]} x {Xtr.shape[1]} ticks; validation {Xva.shape[0]}", flush=True)

    epochs = {k: int(v) for k, v in (kv.split("=") for kv in args.epochs.split(","))}
    classes = build_models(torch, args.window)
    trained, histories = {}, {}
    for name, cls in classes.items():
        model = cls()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        best, best_state, hist = math.inf, None, []
        n = Xtr.shape[0]
        for ep in range(epochs[name]):
            if (time.time() - t0) / 60 > args.max_minutes:
                print("minute ceiling reached; stopping training early", flush=True)
                break
            model.train()
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n, args.batch):
                idx = perm[i:i + args.batch]
                g, lv = model(Xtr[idx])
                loss = nll(g, lv, Ytr[idx], Mtr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss) * len(idx)
            model.eval()
            with torch.no_grad():
                g, lv = model(Xva)
                va = float(nll(g, lv, Yva, Mva))
                va_abs = float((torch.abs(g - Yva) * Mva).sum() / Mva.sum())
            hist.append({"epoch": ep, "train_nll": tot / n, "val_nll": va, "val_abs_err": va_abs,
                         "elapsed_s": time.time() - t0})
            print(f"{name} epoch {ep}: train {tot / n:.4f} val {va:.4f} |err| {va_abs:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if va < best:
                best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        trained[name] = model
        histories[name] = hist
        torch.save(best_state, out / f"{name}.pt")

    # Scoring: test split (in-distribution families, new seed) and dev confounds (OOD).
    def estimates(cell):
        res = {"rls": tick_aligned(rls_replay(cell), cell["cursors"])}
        E, L, T, F = cell["feats"].shape
        x = torch.from_numpy(cell["feats"].reshape(E * L, T, F))
        with torch.no_grad():
            for name, model in trained.items():
                g, lv = model(x)
                res[name] = tick_aligned(g.numpy().reshape(E, L, T), cell["cursors"])
                res[name + "_sigma"] = tick_aligned(np.exp(0.5 * lv.numpy()).reshape(E, L, T), cell["cursors"])
        return res

    metrics = {"test": {}, "dev_confounds": {}, "curves": {}, "calibration": {}}
    calib = {name: ([], []) for name in trained}
    for split_name, cells in (("test", test), ("dev_confounds", dev_conf)):
        for key, cell in cells.items():
            est = estimates(cell)
            row = {}
            for name in ("rls",) + tuple(trained):
                row[name] = score(est[name], cell)
            metrics[split_name]["|".join(key)] = row
            if split_name == "test":
                for name in trained:
                    alive = cell["alive"][:, None, :].repeat(len(leg_idx), 1)
                    calib[name][0].append(est[name + "_sigma"][alive]); calib[name][1].append(np.abs(est[name] - cell["labels"])[alive])
            if key[0] == "gain_055" and key[1] == "declared" and split_name == "test":
                metrics["curves"][key[2]] = {name: error_curve(est[name], cell)[0].tolist() for name in ("rls",) + tuple(trained)}
    for name in trained:
        s = np.concatenate(calib[name][0]); e = np.concatenate(calib[name][1])
        edges = np.quantile(s, [0, 0.25, 0.5, 0.75, 1.0])
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (s >= lo) & (s <= hi)
            bins.append({"sigma_lo": float(lo), "sigma_hi": float(hi), "mean_abs_err": float(e[sel].mean()), "n": int(sel.sum())})
        metrics["calibration"][name] = {"bins": bins, "spearman": float(spearman(s, e))}

    # Aggregates per (family, preset) over the four controller traces.
    def aggregate(split):
        agg = {}
        for key, row in metrics[split].items():
            fam, preset, method = key.split("|")
            for name, m in row.items():
                a = agg.setdefault((fam, preset), {}).setdefault(name, {"fault": [], "healthy": [], "settle": [], "never": []})
                if m.get("fault_abs_err") is not None:
                    a["fault"].append(m["fault_abs_err"])
                if m.get("healthy_abs_dev") is not None:
                    a["healthy"].append(m["healthy_abs_dev"])
                if m.get("settle_median_ticks") is not None:
                    a["settle"].append(m["settle_median_ticks"])
                if m.get("settle_never_frac") is not None:
                    a["never"].append(m["settle_never_frac"])
        table = {}
        for (fam, preset), names_ in agg.items():
            table["|".join((fam, preset))] = {name: {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}
                                              for name, vals in names_.items()}
        return table

    metrics["test_by_family_preset"] = aggregate("test")
    metrics["confounds_by_family_preset"] = aggregate("dev_confounds")
    metrics["rls_replay_check"] = rls_check
    metrics["histories"] = histories
    metrics["elapsed_minutes"] = (time.time() - t0) / 60
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))

    manifest = {
        "experiment": "LE-1 learned gain estimators vs RLS on recorded bench telemetry",
        "inputs": {"dev_traces": args.dev, "test_traces": args.test,
                   "train_families": GAIN_FAMILIES, "ood_families": CONFOUND_FAMILIES,
                   "train_episodes": "0-5 of each dev cell", "validation_episodes": "6-7 of each dev cell",
                   "test": "all 8 episodes of each registered test cell (seed 13000)"},
        "features": ["phi/0.1", "y/0.1", "released", "valid", "gap/10", "velocity/5"],
        "models": {"mlp": f"window {args.window}, 2x128 ReLU", "gru": "GRU(64)", "transformer": "2 layers, d=64, 4 heads, causal"},
        "loss": "Gaussian NLL (mean + log-variance heads), gain clipped to [0.2, 1.5] by a sigmoid",
        "epochs": epochs, "seed": args.seed, "batch": args.batch,
        "torch": torch.__version__, "numpy": np.__version__,
        "source_commit": git_rev(Path(__file__).resolve().parents[1]),
        "leg_servos": names, "elapsed_minutes": metrics["elapsed_minutes"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    write_report(out, metrics, manifest)
    make_figures(out, metrics)
    print(f"done in {metrics['elapsed_minutes']:.1f} min -> {out}", flush=True)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def write_report(out, metrics, manifest):
    names = ("rls", "mlp", "gru", "transformer")
    lines = ["# LE-1: learned gain estimators versus RLS (recorded bench telemetry)", "",
             f"RLS replay check: max |replayed - logged| = {metrics['rls_replay_check']['max_abs_diff_vs_logged']:.2e} "
             f"over {metrics['rls_replay_check']['cells']} estimated_inverse cells.", "",
             "## Test split (seed 13000), mean over the four controller traces of each cell", "",
             "| family | preset | " + " | ".join(f"{n} fault err" for n in names) + " | " + " | ".join(f"{n} settle" for n in names) + " |",
             "|---|---|" + "---|" * (2 * len(names))]
    for key, row in sorted(metrics["test_by_family_preset"].items()):
        fam, preset = key.split("|")
        cells = [f"{row[n]['fault']:.4f}" if row[n]["fault"] is not None else "–" for n in names]
        sett = [f"{row[n]['settle']:.0f}" if row[n]["settle"] is not None else "–" for n in names]
        lines.append(f"| {fam} | {preset} | " + " | ".join(cells) + " | " + " | ".join(sett) + " |")
    lines += ["", "## Healthy-plant deviation |ĝ − 1| on the test split (should be 0)", "",
              "| family | preset | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for key, row in sorted(metrics["test_by_family_preset"].items()):
        fam, preset = key.split("|")
        lines.append(f"| {fam} | {preset} | " + " | ".join(f"{row[n]['healthy']:.4f}" if row[n]["healthy"] is not None else "–" for n in names) + " |")
    lines += ["", "## Out-of-distribution confounds (development split; true gain is 1 throughout)", "",
              "| family | preset | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for key, row in sorted(metrics["confounds_by_family_preset"].items()):
        fam, preset = key.split("|")
        lines.append(f"| {fam} | {preset} | " + " | ".join(f"{row[n]['healthy']:.4f}" if row[n]["healthy"] is not None else "–" for n in names) + " |")
    lines += ["", "## Confidence calibration on the test split (quartiles of predicted σ)", ""]
    for n, c in metrics["calibration"].items():
        lines.append(f"- {n}: Spearman(σ, |err|) = {c['spearman']:.3f}; " + "; ".join(
            f"σ∈[{b['sigma_lo']:.3f},{b['sigma_hi']:.3f}] → |err| {b['mean_abs_err']:.4f}" for b in c["bins"]))
    lines += ["", f"Training: {json.dumps(manifest['epochs'])}; elapsed {metrics['elapsed_minutes']:.1f} min on CPU."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def make_figures(out, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    names = ("rls", "mlp", "gru", "transformer")
    colors = {"rls": "#6b7280", "mlp": "#2a6f97", "gru": "#e07b2a", "transformer": "#8e44ad"}
    # 1. error vs ticks since onset, gain 0.55 declared, per controller trace
    curves = metrics["curves"]
    fig, axes = plt.subplots(1, len(curves), figsize=(7.0, 2.3), sharey=True)
    for ax, (method, c) in zip(np.atleast_1d(axes), sorted(curves.items())):
        for n in names:
            v = np.asarray(c[n], float)
            v[v == 0.0] = np.nan            # no surviving servo-episode at that lag
            ax.plot(np.arange(len(v)) / 50.0, v, color=colors[n], lw=1.4, label=n)
        ax.set_title(f"trace: {method}", fontsize=8); ax.set_xlabel("s since onset"); ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("|ĝ − g|  (gain 0.55, declared)")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_error_curves.png"); fig.savefig(out / "fig_error_curves.pdf"); plt.close(fig)
    # 2. fault error and healthy deviation per family x preset
    fam_short = {"gain_085": "0.85", "gain_070": "0.70", "gain_055": "0.55", "gain_070_return": "0.70\u21921",
                 "sensor_scale_080": "sens\u00d70.8", "sensor_bias": "bias", "damping_x3": "damp\u00d73", "stale_telemetry": "stale"}
    pre_short = {"exact": "exact", "declared_fast": "decl.\u00b70", "declared": "decl."}
    fam_order = list(fam_short); pre_order = list(pre_short)

    def ordered(tab):
        keys = [k for k in tab]
        return sorted(keys, key=lambda k: (fam_order.index(k.split("|")[0]), pre_order.index(k.split("|")[1])))

    def label(k):
        f, p = k.split("|"); return f"{fam_short[f]}\n{pre_short[p]}"

    tab = metrics["test_by_family_preset"]
    keys = ordered(tab)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(keys)); w = 0.2
    for i, n in enumerate(names):
        axes[0].bar(x + (i - 1.5) * w, [tab[k][n]["fault"] or 0 for k in keys], w, color=colors[n], label=n)
        axes[1].bar(x + (i - 1.5) * w, [tab[k][n]["healthy"] or 0 for k in keys], w, color=colors[n], label=n)
    for ax, t in zip(axes, ("fault-window |\u011d \u2212 g|", "healthy-plant |\u011d \u2212 1|")):
        ax.set_xticks(x); ax.set_xticklabels([label(k) for k in keys], fontsize=6); ax.set_title(t, fontsize=8); ax.grid(alpha=0.25, axis="y")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_test_bars.png"); fig.savefig(out / "fig_test_bars.pdf"); plt.close(fig)
    # 3. out-of-distribution families
    tab = metrics["confounds_by_family_preset"]
    keys = ordered(tab)
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    x = np.arange(len(keys))
    for i, n in enumerate(names):
        ax.bar(x + (i - 1.5) * w, [tab[k][n]["healthy"] or 0 for k in keys], w, color=colors[n], label=n)
    ax.set_xticks(x); ax.set_xticklabels([label(k) for k in keys], fontsize=6)
    ax.set_title("out-of-distribution families: healthy-plant |\u011d \u2212 1| (stale: gain 0.70 after onset, scored before it)", fontsize=8)
    ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_confounds.png"); fig.savefig(out / "fig_confounds.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
