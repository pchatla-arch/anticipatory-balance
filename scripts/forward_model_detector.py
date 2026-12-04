#!/usr/bin/env python3
# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""Learned forward model of the leg servos as a fault detector (post-paper experiment FM-1).

The model-based reading of the execution layer: a world model is a learned forward model
of the plant, and its prediction residual is evidence that the plant has changed. Here the
minimal version — a GRU that predicts the next released packet's encoder position and effort
of each leg servo from the released history and the next commanded target — is trained on
the healthy family of the development split only, so it never sees a fault. Its standardized
residual feeds a two-sided CUSUM (Page's test). Three detectors are compared on the registered
test-split traces:

  fm_gru     CUSUM on the learned forward model's residual
  unit_gain  CUSUM on the physics-prior relative residual (y - phi)/|phi| on excited samples
             (the servo model with g = 1 and no learning: the per-sample gain estimate minus one)
  rls_band   first decision tick at which the bench's RLS estimate leaves the gate's dead band
             (|g_hat - 1| > 0.10) for three consecutive ticks
  gate_apply first decision tick at which the frozen gate actually requested a correction
             (reason code APPLY on the heuristic_gate traces)

CUSUM thresholds are set on held-out healthy development episodes to one false alarm per
hundred servo-episodes, then the test split is scored once. Outputs go to
results/forward_model_detector_v0/ (append-only).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learned_estimator as L  # noqa: E402

DQ_SCALE, Y_SCALE = 0.05, 0.1
CUSUM_K = 0.5
FA_TARGET = 0.01          # false alarms per healthy servo-episode used to set the threshold
DEAD_BAND, BAND_RUN = 0.10, 3
EXCITATION_FLOOR = 0.02   # rad, the gate's excitation threshold


def fm_inputs(cell):
    """Per-packet inputs (E, L, T, 8) and next-packet targets (E, L, T, 2) with a label mask."""
    f = cell["feats"]
    E, Lg, T, F = f.shape
    z, q = cell["z"], cell["q"]
    z_next = np.concatenate([z[:, :, 1:], z[:, :, -1:]], axis=2)
    x = np.concatenate([f, q[..., None], z_next[..., None]], axis=3).astype(np.float32)
    rel = cell["released"][:, None, :]
    rel_next = np.concatenate([rel[:, :, 1:], np.zeros_like(rel[:, :, :1])], axis=2)
    dq = (np.concatenate([q[:, :, 1:], q[:, :, -1:]], axis=2) - q) / DQ_SCALE
    y_next = np.concatenate([cell["y"][:, :, 1:], cell["y"][:, :, -1:]], axis=2) / Y_SCALE
    tgt = np.stack([dq, y_next], axis=3).astype(np.float32)
    mask = (rel & rel_next & cell["alive"][:, None, :]).astype(np.float32)
    mask = np.broadcast_to(mask, (E, Lg, T)).copy()
    return x, tgt, mask


def residual_per_packet(pred, tgt, mask):
    """Standardized residual magnitude per packet index (E, L, T); 0 where there is no label."""
    r = (pred - tgt) * mask[..., None]
    return r


def cusum(e, k=CUSUM_K):
    """One-sided CUSUM (Page) over the last axis of a standardized residual magnitude."""
    sp = np.zeros(e.shape[:-1])
    out = np.zeros_like(e)
    for s in range(e.shape[-1]):
        sp = np.maximum(0.0, sp + e[..., s] - k)
        out[..., s] = sp
    return out


def first_alarm(stat_tick, thresh, cell):
    """Per servo-episode: first decision tick with stat > thresh (np.inf if none); ticks before the fall only."""
    E, Lg, T = stat_tick.shape
    out = np.full((E, Lg), np.inf)
    for e in range(E):
        alive = cell["alive"][e]
        for j in range(Lg):
            hit = np.where((stat_tick[e, j] > thresh) & alive)[0]
            if hit.size:
                out[e, j] = hit[0]
    return out


def delays_and_false(first, cell):
    """Detection delay (ticks after onset) and pre-onset false alarms per servo-episode."""
    onset = cell["onset"]
    E, Lg = first.shape
    delay, false = [], []
    for e in range(E):
        for j in range(Lg):
            t = first[e, j]
            if not cell["active"][e].any():
                false.append(np.isfinite(t)); continue
            false.append(np.isfinite(t) and t < onset[e])
            if np.isfinite(t) and t >= onset[e]:
                delay.append(t - onset[e])
            elif not np.isfinite(t):
                delay.append(np.inf)
            else:
                delay.append(np.nan)   # alarmed before the fault: no valid delay
    return np.asarray(delay, float), np.asarray(false, bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="results/bench_dev_cpu_v1_frozen")
    ap.add_argument("--test", default="results/bench_test_cpu_v1_frozen")
    ap.add_argument("--out", default="results/forward_model_detector_v0")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    import torch
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(args.threads)
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    act = json.loads((Path(args.dev) / "declared" / "actuators.json").read_text())
    kp = np.asarray(act["kp"], np.float32)
    leg_idx = np.asarray([i for i, m in enumerate(act["leg_mask"]) if m])

    dev_healthy = L.load_split(args.dev, ("healthy",), L.PRESETS, L.METHODS, kp, leg_idx)
    dev_conf = L.load_split(args.dev, L.CONFOUND_FAMILIES, L.PRESETS, L.METHODS, kp, leg_idx)
    test = L.load_split(args.test, L.GAIN_FAMILIES[:4], L.PRESETS, L.METHODS, kp, leg_idx)

    def stack(cells, episodes):
        X, Y, M = [], [], []
        for c in cells.values():
            x, y, m = fm_inputs(c)
            x, y, m = x[episodes], y[episodes], m[episodes]
            E, Lg, T, F = x.shape
            X.append(x.reshape(E * Lg, T, F)); Y.append(y.reshape(E * Lg, T, 2)); M.append(m.reshape(E * Lg, T))
        return tuple(torch.from_numpy(np.concatenate(a)) for a in (X, Y, M))

    Xtr, Ytr, Mtr = stack(dev_healthy, slice(0, 6))
    Xva, Yva, Mva = stack(dev_healthy, slice(6, 8))
    nn = torch.nn

    class FM(nn.Module):
        """Heteroscedastic one-step forward model: mean and log-variance of (dq, y) of the next packet."""

        def __init__(self, d=64):
            super().__init__()
            self.gru = nn.GRU(Xtr.shape[-1], d, batch_first=True)
            self.out = nn.Linear(d, 4)

        def forward(self, x):
            h, _ = self.gru(x)
            o = self.out(h)
            return o[..., :2], torch.clamp(o[..., 2:], -8.0, 4.0)

    def fm_loss(mu, lv, y, m):
        nll = 0.5 * (lv + (mu - y) ** 2 / lv.exp()).sum(-1)
        return (nll * m).sum() / m.sum().clamp(min=1)

    model = FM(); opt = torch.optim.Adam(model.parameters(), 1e-3)
    best, best_state, hist = np.inf, None, []
    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(Xtr.shape[0]); tot = 0.0
        for i in range(0, Xtr.shape[0], 128):
            idx = perm[i:i + 128]
            mu, lv = model(Xtr[idx])
            loss = fm_loss(mu, lv, Ytr[idx], Mtr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            mu, lv = model(Xva); va = float(fm_loss(mu, lv, Yva, Mva))
            va_mse = float((((mu - Yva) ** 2).sum(-1) * Mva).sum() / Mva.sum())
        hist.append({"epoch": ep, "train_nll": tot / Xtr.shape[0], "val_nll": va, "val_mse": va_mse})
        print(f"fm epoch {ep}: train nll {tot / Xtr.shape[0]:.4f} val nll {va:.4f} mse {va_mse:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if va < best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, out / "fm_gru.pt")

    # Residual statistics on healthy validation episodes -> standardization and thresholds.
    def residuals(cell):
        x, y, m = fm_inputs(cell)
        E, Lg, T, F = x.shape
        with torch.no_grad():
            mu, lv = model(torch.from_numpy(x.reshape(E * Lg, T, F)))
        mu = mu.numpy().reshape(E, Lg, T, 2); sd = np.exp(0.5 * lv.numpy()).reshape(E, Lg, T, 2)
        r_fm = residual_per_packet(mu, y, m) / sd          # standardized by the model's own predicted sigma
        # physics prior g = 1: relative effort residual (y - phi)/|phi|, i.e. the per-sample gain
        # estimate minus one, where the sample is excited enough to carry information
        phi = cell["phi"]
        excited = np.abs(phi) >= EXCITATION_FLOOR
        r_unit = np.where(excited, (cell["y"] - phi) / np.maximum(np.abs(phi), EXCITATION_FLOOR), 0.0)
        r_unit = r_unit * cell["released"][:, None, :] * cell["valid"]
        return r_fm, r_unit, m

    # Per-component standardization of the forward-model residual, then residual magnitudes
    # a_fm, a_unit per packet; the CUSUM runs on the magnitude standardized on healthy validation data.
    va_fm, va_unit = [], []
    for c in dev_healthy.values():
        r_fm, r_unit, m = residuals(c)
        va_fm.append(r_fm[6:8][m[6:8] > 0])
        va_unit.append(r_unit[6:8][(c["released"][6:8, None, :] & c["valid"][6:8] & (np.abs(c["phi"][6:8]) >= EXCITATION_FLOOR))])
    va_fm = np.concatenate(va_fm); va_unit = np.concatenate(va_unit)
    sig_fm = va_fm.std(axis=0) + 1e-6; mu_fm = va_fm.mean(axis=0)

    def magnitudes(cell):
        r_fm, r_unit, m = residuals(cell)
        a_fm = np.sqrt((((r_fm - mu_fm) / sig_fm) ** 2).sum(-1) / 2.0)
        a_unit = np.abs(r_unit)
        rel = cell["released"][:, None, :] & cell["valid"] & (np.abs(cell["phi"]) >= EXCITATION_FLOOR)
        return a_fm, (m > 0), a_unit, rel

    mag_fm, mag_unit = [], []
    for c in dev_healthy.values():
        a_fm, m_fm, a_unit, m_unit = magnitudes(c)
        mag_fm.append(a_fm[6:8][m_fm[6:8]]); mag_unit.append(a_unit[6:8][m_unit[6:8]])
    mag_fm = np.concatenate(mag_fm); mag_unit = np.concatenate(mag_unit)
    mu_a_fm, sig_a_fm = mag_fm.mean(), mag_fm.std() + 1e-6
    mu_a_unit, sig_a_unit = mag_unit.mean(), mag_unit.std() + 1e-6

    def stats_for(cell):
        a_fm, m_fm, a_unit, m_unit = magnitudes(cell)
        e_fm = np.where(m_fm, (a_fm - mu_a_fm) / sig_a_fm, 0.0)
        e_unit = np.where(m_unit, (a_unit - mu_a_unit) / sig_a_unit, 0.0)
        s_fm = L.tick_aligned(cusum(e_fm), cell["cursors"]); s_unit = L.tick_aligned(cusum(e_unit), cell["cursors"])
        g_rls = L.tick_aligned(L.rls_replay(cell), cell["cursors"])
        return s_fm, s_unit, g_rls

    # Thresholds from healthy validation episodes: FA_TARGET false alarms per servo-episode.
    peaks_fm, peaks_unit = [], []
    for c in dev_healthy.values():
        s_fm, s_unit, _ = stats_for(c)
        alive = np.broadcast_to(c["alive"][:, None, :], s_fm.shape)
        peaks_fm.append(np.where(alive, s_fm, 0)[6:8].max(-1).ravel()); peaks_unit.append(np.where(alive, s_unit, 0)[6:8].max(-1).ravel())
    peaks_fm = np.concatenate(peaks_fm); peaks_unit = np.concatenate(peaks_unit)
    h_fm = float(np.quantile(peaks_fm, 1 - FA_TARGET)); h_unit = float(np.quantile(peaks_unit, 1 - FA_TARGET))
    print(f"thresholds: fm {h_fm:.2f} unit {h_unit:.2f} (healthy val servo-episodes {peaks_fm.size})", flush=True)

    def band_first(g_rls, cell):
        E, Lg, T = g_rls.shape
        first = np.full((E, Lg), np.inf)
        off = np.abs(g_rls - 1.0) > DEAD_BAND
        for e in range(E):
            for j in range(Lg):
                for t in range(T - BAND_RUN):
                    if not cell["alive"][e, t]:
                        break
                    if off[e, j, t:t + BAND_RUN].all():
                        first[e, j] = t; break
        return first

    def gate_first(cell):
        E, Lg, T = cell["reason"].shape
        first = np.full((E, Lg), np.inf)
        for e in range(E):
            for j in range(Lg):
                hit = np.where((cell["reason"][e, j] == 0) & cell["alive"][e])[0]
                if hit.size:
                    first[e, j] = hit[0]
        return first

    results = {"thresholds": {"fm_gru": h_fm, "unit_gain": h_unit, "fa_target": FA_TARGET, "cusum_k": CUSUM_K},
               "test": {}, "dev_confounds": {}, "history": hist, "sweep": {}}
    # Delay / miss / false-alarm trade-off of the two CUSUM detectors at looser false-alarm targets
    # (thresholds still set on healthy validation data), declared preset, per family.
    for fa in (0.01, 0.05, 0.10, 0.20):
        hf = float(np.quantile(peaks_fm, 1 - fa)); hu = float(np.quantile(peaks_unit, 1 - fa))
        for key, cell in test.items():
            if key[1] != "declared":
                continue
            s_fm, s_unit, _ = stats_for(cell)
            for name, stat, h in (("fm_gru", s_fm, hf), ("unit_gain", s_unit, hu)):
                delay, false = delays_and_false(first_alarm(stat, h, cell), cell)
                d = delay[np.isfinite(delay)]
                row = results["sweep"].setdefault(f"{fa}|{key[0]}|{name}", {"delays": [], "false": [], "missed": []})
                if d.size: row["delays"].append(float(np.median(d)))
                row["false"].append(float(np.mean(false))); row["missed"].append(float(np.mean(np.isinf(delay))))
    results["sweep"] = {k: {"median_delay": (float(np.mean(v["delays"])) if v["delays"] else None), "false": float(np.mean(v["false"])),
                            "missed": float(np.mean(v["missed"])), "threshold_fa": float(k.split("|")[0])} for k, v in results["sweep"].items()}
    for split_name, cells in (("test", test), ("dev_confounds", dev_conf)):
        for key, cell in cells.items():
            s_fm, s_unit, g_rls = stats_for(cell)
            dets = {"fm_gru": first_alarm(s_fm, h_fm, cell), "unit_gain": first_alarm(s_unit, h_unit, cell),
                    "rls_band": band_first(g_rls, cell)}
            if key[2] == "heuristic_gate":
                dets["gate_apply"] = gate_first(cell)
            row = {}
            for name, first in dets.items():
                delay, false = delays_and_false(first, cell)
                d = delay[np.isfinite(delay)]
                row[name] = {"median_delay_ticks": float(np.median(d)) if d.size else None,
                             "p90_delay_ticks": float(np.quantile(d, 0.9)) if d.size else None,
                             "detected_frac": float(np.mean(np.isfinite(delay))) if delay.size else None,
                             "missed_frac": float(np.mean(np.isinf(delay))) if delay.size else None,
                             "false_alarm_frac": float(np.mean(false)) if false.size else None,
                             "n_servo_episodes": int(false.size)}
            results[split_name]["|".join(key)] = row

    def aggregate(split):
        agg = {}
        for key, row in results[split].items():
            fam, preset, method = key.split("|")
            for name, m in row.items():
                a = agg.setdefault("|".join((fam, preset)), {}).setdefault(name, {"delay": [], "p90": [], "false": [], "missed": []})
                if m["median_delay_ticks"] is not None: a["delay"].append(m["median_delay_ticks"])
                if m["p90_delay_ticks"] is not None: a["p90"].append(m["p90_delay_ticks"])
                if m["false_alarm_frac"] is not None: a["false"].append(m["false_alarm_frac"])
                if m["missed_frac"] is not None: a["missed"].append(m["missed_frac"])
        return {k: {n: {kk: (float(np.mean(v)) if v else None) for kk, v in vals.items()} for n, vals in names_.items()}
                for k, names_ in agg.items()}

    results["test_by_family_preset"] = aggregate("test")
    results["confounds_by_family_preset"] = aggregate("dev_confounds")
    results["elapsed_minutes"] = (time.time() - t0) / 60
    (out / "metrics.json").write_text(json.dumps(results, indent=1))
    manifest = {"experiment": "FM-1 learned forward-model residual as a fault detector",
                "train": "healthy family of the development split, episodes 0-5 (all presets and controller traces); validation 6-7",
                "model": "heteroscedastic GRU(64): mean and log-variance of the next released packet's (dq/0.05, y/0.1) from released history, current position and next target; residual standardized by the predicted sigma",
                "detectors": ["fm_gru", "unit_gain", "rls_band", "gate_apply"], "cusum_k": CUSUM_K,
                "threshold_rule": f"{FA_TARGET} false alarms per healthy validation servo-episode",
                "epochs": args.epochs, "seed": args.seed, "torch": torch.__version__,
                "source_commit": L.git_rev(Path(__file__).resolve().parents[1]), "elapsed_minutes": results["elapsed_minutes"]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    write_report(out, results)
    make_figure(out, results)
    print(f"done in {results['elapsed_minutes']:.1f} min -> {out}", flush=True)


def write_report(out, results):
    names = ("fm_gru", "unit_gain", "rls_band", "gate_apply")
    lines = ["# FM-1: learned forward-model residual as a fault detector", "",
             f"CUSUM thresholds (one false alarm per hundred healthy servo-episodes): fm_gru {results['thresholds']['fm_gru']:.2f}, "
             f"unit_gain {results['thresholds']['unit_gain']:.2f}; k = {results['thresholds']['cusum_k']}.", "",
             "## Test split: median detection delay in ticks after onset (p90) · false alarms before onset · missed", "",
             "| family | preset | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for key, row in sorted(results["test_by_family_preset"].items()):
        fam, preset = key.split("|")
        cells = []
        for n in names:
            m = row.get(n)
            if m is None or m["delay"] is None:
                cells.append("–"); continue
            cells.append(f"{m['delay']:.0f} ({m['p90']:.0f}) · FA {m['false']:.3f} · miss {m['missed']:.2f}")
        lines.append(f"| {fam} | {preset} | " + " | ".join(cells) + " |")
    lines += ["", "## Confound families (true gain 1): alarm fraction per servo-episode", "",
              "| family | preset | " + " | ".join(names[:3]) + " |", "|---|---|" + "---|" * 3]
    for key, row in sorted(results["confounds_by_family_preset"].items()):
        fam, preset = key.split("|")
        lines.append(f"| {fam} | {preset} | " + " | ".join(f"{row[n]['false']:.3f}" if row.get(n) and row[n]["false"] is not None else "–" for n in names[:3]) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")


def make_figure(out, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    names = ("fm_gru", "unit_gain", "rls_band", "gate_apply")
    colors = {"fm_gru": "#8e44ad", "unit_gain": "#6b7280", "rls_band": "#2a6f97", "gate_apply": "#c0392b"}
    tab = results["test_by_family_preset"]; keys = sorted(tab)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(keys)); w = 0.2
    for i, n in enumerate(names):
        axes[0].bar(x + (i - 1.5) * w, [tab[k][n]["delay"] if tab[k].get(n) and tab[k][n]["delay"] is not None else 0 for k in keys], w, color=colors[n], label=n)
        axes[1].bar(x + (i - 1.5) * w, [tab[k][n]["false"] if tab[k].get(n) and tab[k][n]["false"] is not None else 0 for k in keys], w, color=colors[n], label=n)
    for ax, t in zip(axes, ("median detection delay (ticks after onset)", "false alarms before onset (fraction)")):
        ax.set_xticks(x); ax.set_xticklabels([k.replace("|", "\n") for k in keys], fontsize=6); ax.set_title(t, fontsize=8); ax.grid(alpha=0.25, axis="y")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_detectors.png"); fig.savefig(out / "fig_detectors.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
