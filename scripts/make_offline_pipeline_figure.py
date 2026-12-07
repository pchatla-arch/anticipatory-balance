#!/usr/bin/env python3
"""Offline training, deployment artifacts and evaluation (block diagram). Output: paper/figures/offline_pipeline.{pdf,png}"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "serif", "font.size": 7})
fig, ax = plt.subplots(figsize=(7.2, 1.95)); ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
C = {"off": "#e8eef6", "frozen": "#e6e6e6", "ev": "#e9f3e6", "fut": "white"}

def box(x, y, w, h, title, sub, kind, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1", fc=C[kind], ec="#444", lw=0.8, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=7, weight="bold")
    ax.text(x + w / 2, y + h / 2 - 2.0, sub, ha="center", va="center", fontsize=6.2, color="0.2", linespacing=1.15)

def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))

W, H = 23, 9.2
rows = [(24, [("Simulation and draws", "G1 + gain curriculum;\nregistered scenario draws", "off"),
              ("PPO training", "nominal / fault-randomized /\nhistory-conditioned", "off"),
              ("Frozen checkpoints", "deployed walker: nominal_s1\nno online gradient update", "frozen")]),
        (12.5, [("Recorded telemetry", "development + P2 episodes;\ntrue gain used as label only", "off"),
                ("Estimator training", "LE-1, FM-1, RSSM:\nprediction + KL + gain NLL", "off"),
                ("Exported RSSM weights", "JAX runtime state;\nRLS causal position retained", "frozen")]),
        (1, [("Paired harness", "same scenario IDs and draws;\nseparate split manifests", "ev"),
             ("Traces and rows", "validation, paired metrics,\nplots, checkpoint audit", "ev")])]
xs = [1, 28, 55]
for y, items in rows:
    for i, (t, s, k) in enumerate(items):
        box(xs[i], y, W, H, t, s, k)
        if i: arrow(xs[i - 1] + W + 0.5, y + H / 2, xs[i] - 0.5, y + H / 2)
box(82, 1, 17, 32, "Future only", "whole-body model\n\nresidual RL\n\ndistillation\n\nnonlinear inverse\n\n(not trained\nor evaluated)", "fut", dashed=True)
fig.savefig(ROOT / "paper/figures/offline_pipeline.pdf", bbox_inches="tight"); fig.savefig(ROOT / "paper/figures/offline_pipeline.png", dpi=200, bbox_inches="tight")
