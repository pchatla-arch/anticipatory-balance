#!/usr/bin/env python3
"""Evidence figures for Appendix K, from result files and the committed seed-44 clips.
  python scripts/make_evidence_figures.py --footage /tmp/s44 --out paper/figures
Boxplot: per-episode post-fault loss and healthy-plant spurious offset for the six arms (development split,
declared telemetry, n = 8 paired episodes per cell; points are episodes). Filmstrip: seed-44 navigation clips,
gain 0.55 on the leg servos from t = 4.0 s (frames from the rendered clips; no editing)."""
import argparse, csv, subprocess, tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

R = Path("results")
ARMS = [("none", "no corr."), ("heuristic_gate", "gate"), ("wm_inverse", "WM uncert."), ("wm_rollout", "WM rollout"),
        ("estimated_inverse", "RLS inverse"), ("oracle", "oracle")]
COL = {"none": "#6b7280", "heuristic_gate": "#2a6f97", "estimated_inverse": "#8a6bbf", "wm_inverse": "#e07b2a", "wm_rollout": "#2f9e6f", "oracle": "#111827"}


def rows():
    out = []
    for run in ("bench_dev_cpu_v1_frozen", "bench_dev_wm_v0"):
        with open(R / run / "declared" / "episodes.csv") as f:
            out += [r for r in csv.DictReader(f)]
    return out


def box(ax, data, key, fam, title, ylabel, log=False):
    vals, labs, cols = [], [], []
    for m, lab in ARMS:
        v = [float(r[key]) for r in data if r["family"] == fam and r["method"] == m]
        if v:
            vals.append(v); labs.append(lab); cols.append(COL[m])
    bp = ax.boxplot(vals, patch_artist=True, widths=0.55, medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, v in enumerate(vals, 1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color="black", zorder=3)
    ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=7)
    ax.set_title(title, fontsize=9); ax.set_ylabel(ylabel, fontsize=8)
    if log:
        ax.set_yscale("log")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def boxplot(out):
    data = rows()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    box(axs[0], data, "postfault_loss", "gain_055", "gain 0.55: post-fault loss", "loss (capped at 4)", log=True)
    box(axs[1], data, "postfault_loss", "gain_070", "gain 0.70: post-fault loss", "loss")
    box(axs[2], data, "harmful_offset_rad", "healthy", "healthy plant: spurious offset", "mean |offset| (rad)")
    fig.tight_layout(); fig.savefig(out / "evidence_boxplot.pdf"); fig.savefig(out / "evidence_boxplot.png", dpi=200); plt.close(fig)


def filmstrip(out, footage):
    arms = [("severe_none", "no correction"), ("severe_gate", "confidence gate"), ("severe_inverse", "RLS inverse")]
    times = [3.0, 4.5, 5.5, 6.5, 12.0, 24.0]
    fig, axs = plt.subplots(len(arms), len(times), figsize=(7.2, 3.3))
    for i, (key, name) in enumerate(arms):
        d = Path(tempfile.mkdtemp())
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(footage / f"{key}.mp4"), str(d / "f_%05d.png")], check=True)
        fr = sorted(d.glob("f_*.png"))
        for j, t in enumerate(times):
            ax = axs[i, j]
            k = min(int(round(t * 10)), len(fr) - 1)
            ended = int(round(t * 10)) >= len(fr)
            img = Image.open(fr[k]).convert("RGB")
            w, h = img.size
            ax.imshow(np.asarray(img.crop((w // 5, h // 6, 4 * w // 5, 5 * h // 6))))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#b04a4a" if ended and key != "severe_inverse" else "#9aa0aa"); s.set_linewidth(2 if ended and key != "severe_inverse" else 0.6)
            if i == 0:
                ax.set_title(f"t = {t:g} s" + ("  (fault at 4.0)" if j == 1 else ""), fontsize=7)
            if j == 0:
                ax.set_ylabel(name, fontsize=7)
            if ended and key != "severe_inverse":
                ax.text(0.5, 0.06, "fell", transform=ax.transAxes, ha="center", color="#b04a4a", fontsize=8, fontweight="bold")
    fig.tight_layout(pad=0.4); fig.savefig(out / "evidence_filmstrip.pdf"); fig.savefig(out / "evidence_filmstrip.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--footage", required=True); ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    boxplot(out); filmstrip(out, Path(a.footage)); print("ok")
