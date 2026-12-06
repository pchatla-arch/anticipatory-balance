#!/usr/bin/env python3
"""Publication-style training curves from the PPO progress logs (the `<step>: reward=<v>` lines
each run writes to <ckpt>/<name>_train.txt). One panel per walker (fine-tuned, history), reward vs
cumulative environment steps, one mean line per walker with a shaded band across training seeds.

  python scripts/make_training_curves.py --roots checkpoints results --out paper/figures

Seeds come from a filename suffix _s2/_s3 (default seed 1); curriculum stages (dr_085 -> dr_070 ->
dr_055) are concatenated in that order into one cumulative-step axis. Reads only committed logs; no
training is run. Renders training_curves.pdf and .png.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"], "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e8ec", "grid.linewidth": 0.8, "axes.edgecolor": "#5b6472",
})

STAGE_ORDER = {"085": 0, "070": 1, "055": 2}   # curriculum: easy -> hard (gain 0.85 -> 0.55)
WALKERS = {"finetune": ("Fault-randomized fine-tuned walker", "#2a6f97"),
           "memory": ("History-conditioned walker", "#2f9e6f")}
LINE_RE = re.compile(r"^(\d+):\s*reward=([-\d.]+)")
NAME_RE = re.compile(r"(finetune|memory)_dr_(\d{3})(?:_s(\d+))?_train\.txt$")


def parse_log(path: Path):
    xs, ys = [], []
    for line in path.read_text().splitlines():
        m = LINE_RE.match(line.strip())
        if m:
            xs.append(int(m.group(1)))
            ys.append(float(m.group(2)))
    return np.array(xs, float), np.array(ys, float)


def collect(roots):
    # logs[walker][seed] = list of (stage_index, steps, rewards)
    logs = defaultdict(lambda: defaultdict(list))
    for root in roots:
        for p in Path(root).rglob("*_train.txt"):
            m = NAME_RE.search(p.name)
            if not m:
                continue
            walker, stage, seed = m.group(1), m.group(2), int(m.group(3) or 1)
            if stage not in STAGE_ORDER:
                continue
            xs, ys = parse_log(p)
            if len(xs) >= 2:
                logs[walker][seed].append((STAGE_ORDER[stage], xs, ys))
    return logs


def seed_curve(stages):
    """Concatenate curriculum stages onto one cumulative-step axis for a single seed."""
    offset, cx, cy = 0.0, [], []
    for _, xs, ys in sorted(stages, key=lambda s: s[0]):
        cx.append(xs + offset)
        cy.append(ys)
        offset += xs.max()
    return np.concatenate(cx), np.concatenate(cy)


def grid_band(curves, n=200):
    """Resample every seed onto a common step grid; return grid, mean, lo, hi (min/max across seeds)."""
    hi_x = min(c[0].max() for c in curves)
    g = np.linspace(0, hi_x, n)
    ys = np.array([np.interp(g, cx, cy) for cx, cy in curves])
    return g, ys.mean(0), ys.min(0), ys.max(0), ys.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["checkpoints", "results"])
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    logs = collect(a.roots)
    present = [w for w in WALKERS if w in logs]
    if not present:
        raise SystemExit("no training logs found under " + ", ".join(a.roots))

    fig, axes = plt.subplots(1, len(present), figsize=(5.2 * len(present), 3.4), squeeze=False)
    for ax, walker in zip(axes[0], present):
        title, color = WALKERS[walker]
        curves = [seed_curve(stages) for stages in logs[walker].values() if stages]
        g, mean, lo, hi, nseed = grid_band(curves)
        gm = g / 1e6
        if nseed >= 2:
            ax.fill_between(gm, lo, hi, color=color, alpha=0.18, linewidth=0)
            band = f"mean, band = min/max over {nseed} seeds"
        else:
            band = "seed 1 (band fills in with seeds 2-3)"
        ax.plot(gm, mean, color=color, lw=2.2)
        for cx, cy in curves:
            ax.plot(cx / 1e6, cy, color=color, lw=0.7, alpha=0.35)
        ax.set_title(title, fontsize=12, color="#1f2a37")
        ax.set_xlabel("environment steps ($\\times10^6$)")
        ax.set_ylabel("episode reward")
        ax.text(0.98, 0.04, band, transform=ax.transAxes, ha="right", fontsize=8.5, color="#5b6472")
        # mark curriculum stage boundaries
        off = 0.0
        for si, xs, _ in sorted(next(iter(logs[walker].values())), key=lambda s: s[0])[:-1]:
            off += xs.max()
            ax.axvline(off / 1e6, color="#b9bfc9", lw=0.8, ls=(0, (4, 3)))

    fig.tight_layout()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training_curves.pdf")
    fig.savefig(out / "training_curves.png", dpi=200)
    print("wrote", out / "training_curves.png",
          "| walkers:", ", ".join(f"{w}={len(logs[w])} seed(s)" for w in present))


if __name__ == "__main__":
    main()
