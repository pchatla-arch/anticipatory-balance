#!/usr/bin/env python3
"""Figures and typeset equations for the final technical report
(docs/adaptive_execution/FINAL_TECHNICAL_REPORT_20261129.md).

Everything here is drawn from committed artefacts, never from live physics:

  architecture        block diagram of the implemented system (same design as ChatGPT's
                      review_audits/2026-11-28/g3_screen/figures/g3_implemented_architecture)
  gate_flow           the frozen heuristic's decision order (estimation.heuristic_gate)
  g3_b2_cells         per-seed fault-window tracking error and outcomes of the 35-episode batch
  g3_b2_outcomes      the 7 x 5 outcome matrix of the same batch (goal tick / fall tick)
  g3_b2_seed44_frames stills from the seed-44 simulator videos (320 x 240, 10 fps)
  eq/*.png            the report's equations, typeset with pdflatex on a 6.5-inch canvas so that
                      they display at text size when a document fits them to its column

  python scripts/make_report_figures.py --out paper/figures \
      --b2-audit docs/adaptive_execution/reviews/g3_b2/claude_audit_20261129T195331Z_2da9b7.json \
      --videos <dir with s44_*.mp4>            # optional; from foresight/experiment-results
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

INK = "#1f2a37"
QUIET = "#5b6472"
EDGE = "#4b5563"
PALETTE = {  # the same families of hue as the review draft's architecture figure
    "perception": ("#eaf3fb", "#3b7ea1"),
    "policy": ("#eef0f4", "#5b6472"),
    "plant": ("#e6f2e8", "#3b8a4f"),
    "execution": ("#fdf3e3", "#c07a1c"),
    "evaluator": ("#fbeaea", "#b04a4a"),
}
METHOD_COLORS = {"none": "#6b7280", "heuristic_gate": "#2a6f97", "estimated_inverse": "#e07b2a", "oracle": "#3a9d5d"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
                         "savefig.dpi": 300, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    return plt


# ----------------------------------------------------------------------------- block diagrams
def _box(ax, x, y, w, h, title, lines, kind, dashed=False, title_size=7.4, line_size=5.6):
    from matplotlib.patches import FancyBboxPatch
    fill, edge = PALETTE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", linewidth=1.1,
                                edgecolor=edge, facecolor=fill, linestyle="--" if dashed else "-"))
    ty = y + h - 2.3
    ax.text(x + w / 2, ty, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=INK)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, ty - 3.9 - 2.9 * i, ln, ha="center", va="top", fontsize=line_size, color=INK)


def _arrow(ax, p0, p1, color=EDGE, dashed=False, lw=1.0, head=True, via=None):
    """Straight or elbow arrow; `via` = list of intermediate points."""
    pts = [p0] + (via or []) + [p1]
    for a, b in zip(pts[:-1], pts[1:]):
        last = b is pts[-1]
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(arrowstyle="-|>" if (head and last) else "-", color=color, lw=lw,
                                    linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0, mutation_scale=9))


def _label(ax, x, y, text, color=QUIET, size=6.2, ha="center", va="center", rotation=0, bg=True):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, rotation=rotation,
            bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none") if bg else None)


def fig_architecture(out: Path):
    plt = style()
    fig, ax = plt.subplots(figsize=(6.5, 6.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 106); ax.axis("off")
    W, H, GAP = 22.6, 13.0, 2.8
    xs = [0.6 + i * (W + GAP) for i in range(4)]
    yA, yB, yC, yD = 76.0, 50.0, 24.0, 5.0
    blue, orange, red = PALETTE["perception"][1], PALETTE["execution"][1], PALETTE["evaluator"][1]
    mid = lambda i: xs[i] + W / 2
    # row A: task layer (navigation demonstration only)
    _box(ax, xs[0], yA, W, H, "Head depth · 10 Hz", ["rendered by MuJoCo (EGL)", "96 × 96 metric depth"], "perception")
    _box(ax, xs[1], yA, W, H, "Obstacle detector", ["flat floor, radius prior 0.30 m", "memory of a confirmed hit"], "perception")
    _box(ax, xs[2], yA, W, H, "Navigator · 50 Hz", ["goal + detour waypoints", "stop rules: tick 30, clearance"], "perception")
    _box(ax, xs[3], yA, W, H, "Disclosed inputs", ["robot world pose (x, y, yaw)", "camera extrinsics, calibration"], "perception")
    # row B: policy, targets, plant
    _box(ax, xs[0], yB, W, H, "Frozen PPO · 50 Hz", ["command + proprioception", "nominal_s1 checkpoint, fixed"], "policy")
    _box(ax, xs[1], yB, W, H, "Nominal joint targets", ["q_nom = q_0 + s·a", "range-clipped reference r"], "policy")
    _box(ax, xs[2], yB, W, H, "Target clipping", ["u = clip(r + δ)", "actuator control range"], "policy")
    _box(ax, xs[3], yB, W, H, "G1 in MuJoCo / MJX", ["position servos, hidden gain g_j", "20 ms control steps"], "plant")
    # row C: execution layer (the subject of the study)
    _box(ax, xs[0], yC, W, H, "Causal RLS observer", ["per joint, released packets only", "ĝ, P, residual, excitation, age"], "execution")
    _box(ax, xs[1], yC, W, H, "Decide · 50 Hz", ["none | frozen gate | inverse", "Δu = (1/ĝ − 1)(r − q̂)"], "execution")
    _box(ax, xs[2], yC, W, H, "Offset limits", ["|δ| ≤ 0.20 rad", "|Δδ| ≤ 2.0 rad/s × 0.02 s"], "execution")
    _box(ax, xs[3], yC, W, H, "Declared telemetry", ["q, q̇, held target, effort", "noise, 1–3 tick delay, 2 % loss"], "execution")
    # row D: evaluator only
    _box(ax, xs[2], yD, 2 * W + GAP, 11.5, "Evaluator / plant injection only",
         ["true leg gain, onset and return ticks; obstacle world pose",
          "fall and contact flags; the oracle's true state — audit only"], "evaluator", dashed=True)
    # sum node between targets and clipping
    sx, sy = xs[1] + W + GAP / 2, yB + H / 2
    ax.add_patch(plt.Circle((sx, sy), 1.3, facecolor="white", edgecolor=EDGE, lw=1.1, zorder=4))
    ax.text(sx, sy - 0.1, "+", ha="center", va="center", fontsize=8, color=INK, zorder=5)
    # task-layer flow
    _arrow(ax, (xs[0] + W, yA + H / 2), (xs[1], yA + H / 2))
    _arrow(ax, (xs[1] + W, yA + H / 2), (xs[2], yA + H / 2))
    top1, top2 = yA + H + 3.5, yA + H + 7.5
    _arrow(ax, (mid(3), yA + H), (mid(1), yA + H), via=[(mid(3), top1), (mid(1), top1)], color=blue)
    _arrow(ax, (mid(2), top1), (mid(2), yA + H), color=blue)
    _label(ax, (mid(1) + mid(2)) / 2, top1, "camera geometry + robot pose", color=blue)
    _arrow(ax, (xs[3] + W, yB + H - 2.0), (mid(0), yA + H), via=[(99.4, yB + H - 2.0), (99.4, top2), (mid(0), top2)], color=blue)
    _label(ax, 50, top2, "scene + articulated state for rendering", color=blue)
    _arrow(ax, (mid(2), yA), (mid(0), yB + H), via=[(mid(2), yA - 6.5), (mid(0), yA - 6.5)])
    _label(ax, (mid(0) + mid(2)) / 2, yA - 6.5, "body command (v_x, 0, ω_z)", color=INK)
    # policy -> targets -> sum -> clipping -> plant
    _arrow(ax, (xs[0] + W, yB + H / 2), (xs[1], yB + H / 2)); _label(ax, xs[0] + W + GAP / 2, yB + H / 2 + 1.9, "a", color=INK, bg=False)
    _arrow(ax, (xs[1] + W, sy), (sx - 1.3, sy)); _label(ax, xs[1] + W + 0.6, sy + 1.9, "r", color=INK, bg=False)
    _arrow(ax, (sx + 1.3, sy), (xs[2], sy))
    _arrow(ax, (xs[2] + W, yB + H / 2), (xs[3], yB + H / 2)); _label(ax, xs[2] + W + GAP / 2, yB + H / 2 + 1.9, "u", color=INK, bg=False)
    # plant -> telemetry -> observer -> decide -> limits -> sum
    _arrow(ax, (mid(3), yB), (mid(3), yC + H), color=orange)
    _label(ax, mid(3), (yB + yC + H) / 2, "post-step capture", color=orange)
    _arrow(ax, (mid(3), yC), (mid(0), yC), via=[(mid(3), yC - 4.0), (mid(0), yC - 4.0)], color=orange)
    _label(ax, (mid(0) + mid(3)) / 2, yC - 4.0, "released packets only; a post-step capture is first usable at the next decision", color=orange)
    _arrow(ax, (xs[0] + W, yC + H / 2), (xs[1], yC + H / 2), color=orange)
    _label(ax, xs[0] + W + GAP / 2, yC + H / 2 + 1.9, "b", color=orange, bg=False)
    _arrow(ax, (mid(1), yB), (mid(1), yC + H)); _label(ax, mid(1), (yB + yC + H) / 2, "reference r", color=INK)
    _arrow(ax, (xs[1] + W, yC + H / 2), (xs[2], yC + H / 2), color=orange)
    _label(ax, xs[1] + W + GAP / 2, yC + H / 2 + 1.9, "Δu", color=orange, bg=False)
    _arrow(ax, (mid(2), yC + H), (sx, sy - 1.3), via=[(mid(2), (yC + H + yB) / 2), (sx, (yC + H + yB) / 2)], color=orange)
    _label(ax, (mid(2) + sx) / 2 + 1.5, (yC + H + yB) / 2, "bounded δ", color=orange)
    # evaluator -> plant (dashed) and the plant -> policy observation loop
    xe = xs[3] - GAP / 2
    _arrow(ax, (xe, yD + 11.5), (xs[3] + 1.4, yB), via=[(xe, yB - 3.2), (xs[3] + 1.4, yB - 3.2)], color=red, dashed=True)
    _label(ax, xe, yC + H / 2, "gain injection", color=red, rotation=90, size=5.8)
    _arrow(ax, (xs[3] + W, yB + 2.4), (xs[0], yB + 2.4), via=[(99.4, yB + 2.4), (99.4, 1.3), (0.3, 1.3), (0.3, yB + 2.4)])
    _label(ax, 50, 1.3, "returned policy observation (proprioception), 50 Hz", color=INK)
    ax.text(0.6, yD + 10.2, "No hidden-truth edge reaches the practical controllers.\nThe navigator's pose and camera inputs are disclosed.\nAll arms run the same observer; 'none' applies δ = 0.",
            ha="left", va="top", fontsize=6.2, color=red, linespacing=1.25)
    ax.text(0.6, 104.8, "Implemented perception-guided navigation and adaptive execution (frozen G1 walker, simulation)",
            ha="left", va="top", fontsize=8.2, fontweight="bold", color=INK)
    ax.text(0.6, 101.6, "task layer (navigation only, blue) · frozen policy and plant (grey, green) · execution layer under study (orange) · evaluator-only (red, dashed)",
            ha="left", va="top", fontsize=6.2, color=QUIET)
    fig.savefig(out / "architecture.png", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out / "architecture.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_gate_flow(out: Path):
    """The frozen heuristic's decision order per joint and tick (estimation.heuristic_gate):
    few_samples -> stale -> residual -> excitation -> dead_band -> apply."""
    plt = style()
    from matplotlib.patches import FancyBboxPatch, Polygon
    fig, ax = plt.subplots(figsize=(6.5, 5.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    cx, dw, dh, bw = 30, 30, 9.5, 46
    red, green, orange = PALETTE["evaluator"][1], PALETTE["plant"][1], PALETTE["execution"][1]
    tests = [
        ("n_valid ≥ 10 samples?", "FEW_SAMPLES", "no valid packet yet, or too few"),
        ("packet age ≤ 3 ticks?", "STALE", "closed on ~34 % of ticks under 1–3 tick latency:\ndecision-time age = latency + 1"),
        ("residual RMS ≤ 0.02?", "RESIDUAL", "rejects the estimator's own transient after a large\ngain step: open on 6 % of leg decisions in the first\n10 ticks after a 0.55 step, 55 % by ticks 20–40"),
        ("excitation ≥ 0.02 rad?", "EXCITATION", "joint not moving: nothing to identify"),
        ("|ĝ − 1| > 0.10?", "DEAD_BAND", "estimate too close to healthy to matter"),
    ]
    y0 = 92.5
    ax.add_patch(FancyBboxPatch((cx - bw / 2, y0 - 3.4), bw, 6.8, boxstyle="round,pad=0,rounding_size=1.0", lw=1.0, edgecolor=orange, facecolor=PALETTE["execution"][0]))
    ax.text(cx, y0, "RLS belief after the newest released packet\n(per joint, every 20 ms tick)", ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.2)
    ys = [y0 - 12.5 - i * 13.5 for i in range(5)]
    for (q, code, note), y in zip(tests, ys):
        ax.add_patch(Polygon([(cx - dw / 2, y), (cx, y + dh / 2), (cx + dw / 2, y), (cx, y - dh / 2)], closed=True, lw=1.0, edgecolor=EDGE, facecolor="white"))
        ax.text(cx, y, q, ha="center", va="center", fontsize=6.6, color=INK)
        ax.annotate("", xy=(62, y), xytext=(cx + dw / 2, y), arrowprops=dict(arrowstyle="-|>", color=red, lw=0.9, mutation_scale=8))
        ax.text(cx + dw / 2 + 1.5, y + 1.5, "no", fontsize=6.3, color=red)
        ax.text(63, y + 1.8, f"request 0 · reason {code}", fontsize=6.8, fontweight="bold", color=INK, va="center")
        ax.text(63, y - 1.4, note, fontsize=5.9, color=QUIET, va="top", linespacing=1.2)
    prev = y0 - 3.4
    for y in ys:
        ax.annotate("", xy=(cx, y + dh / 2), xytext=(cx, prev), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.9, mutation_scale=8))
        if prev != y0 - 3.4:
            ax.text(cx + 1.2, (prev + y + dh / 2) / 2, "yes", fontsize=6.3, color=QUIET, va="center")
        prev = y - dh / 2
    ya = ys[-1] - dh / 2 - 6.5
    ax.annotate("", xy=(cx, ya + 3.2), xytext=(cx, prev), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.9, mutation_scale=8))
    ax.text(cx + 1.2, (prev + ya + 3.2) / 2, "yes", fontsize=6.3, color=QUIET, va="center")
    ax.add_patch(FancyBboxPatch((cx - bw / 2, ya - 3.2), bw, 6.4, boxstyle="round,pad=0,rounding_size=1.0", lw=1.4, edgecolor=green, facecolor=PALETTE["plant"][0]))
    ax.text(cx, ya, "APPLY  Δu = (1/ĝ − 1)(r − q̂)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)
    yb = ya - 10.0
    ax.add_patch(FancyBboxPatch((cx - bw / 2, yb - 3.4), bw, 6.8, boxstyle="round,pad=0,rounding_size=1.0", lw=1.0, edgecolor=EDGE, facecolor="white"))
    ax.text(cx, yb, "bound: clip ±0.20 rad, slew 2 rad/s, then the\nactuator control range (all arms, every tick)", ha="center", va="center", fontsize=6.4, color=INK, linespacing=1.2)
    ax.annotate("", xy=(cx, yb + 3.4), xytext=(cx, ya - 3.2), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.9, mutation_scale=8))
    # every "request 0" road also ends in the bound: one elbow from the right column
    xr = 62
    ax.plot([xr, xr], [ys[-1] - 1.0, yb], color=red, lw=0.9)
    ax.annotate("", xy=(cx + bw / 2, yb), xytext=(xr, yb), arrowprops=dict(arrowstyle="-|>", color=red, lw=0.9, mutation_scale=8))
    ax.text(xr + 1.2, ya - 1.0, "a request of 0 withdraws an existing\noffset at the slew rate, not instantly", fontsize=5.9, color=QUIET, va="center", linespacing=1.2)
    ax.text(1.5, 99.5, "Frozen heuristic gate (d756c37): five tests in this order; the first failure sets the reason code",
            ha="left", va="top", fontsize=8.0, fontweight="bold", color=INK)
    fig.savefig(out / "gate_flow.png", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out / "gate_flow.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ----------------------------------------------------------------------------- G3-B2 figures
CELLS = ["healthy_none", "healthy_gate", "moderate_none", "moderate_gate", "severe_none", "severe_gate", "severe_inverse"]
CELL_LABELS = {"healthy_none": "healthy\nnone", "healthy_gate": "healthy\ngate", "moderate_none": "gain 0.70\nnone",
               "moderate_gate": "gain 0.70\ngate", "severe_none": "gain 0.55\nnone", "severe_gate": "gain 0.55\ngate",
               "severe_inverse": "gain 0.55\ninverse"}
CELL_COLOR = {"none": METHOD_COLORS["none"], "gate": METHOD_COLORS["heuristic_gate"], "inverse": METHOD_COLORS["estimated_inverse"]}


def _b2_rows(audit):
    rows = []
    for r in audit["results"]:
        ep = r["episode"]
        seed, cond, arm = ep.split("_", 2)
        rows.append(dict(seed=int(seed[1:]), cell=f"{cond}_{arm}", arm=arm, ticks=int(r["ticks"]), fell=bool(r["fell"]),
                         goal=bool(r["goal_reached"]), mse=r.get("b2_primary_forward_mse"), fall_tick=r.get("fall_tick")))
    return rows


def fig_b2_cells(out: Path, audit):
    plt = style()
    rows = _b2_rows(audit)
    seeds = sorted({r["seed"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1.1]})
    ax = axes[0]
    for i, c in enumerate(CELLS):
        col = CELL_COLOR[c.split("_")[1]]
        vals = [r["mse"] for r in rows if r["cell"] == c and r["mse"] is not None]
        fell = [r for r in rows if r["cell"] == c and r["fell"]]
        if vals:
            ax.scatter([i] * len(vals), vals, s=18, color=col, zorder=3)
            ax.hlines(float(np.mean(vals)), i - 0.3, i + 0.3, color=col, lw=1.6, zorder=2)
        if fell:
            ax.scatter([i], [0.0], marker="x", s=46, color=col, zorder=3)
            ax.text(i, 0.0013, f"{len(fell)}/5 fell", ha="center", va="bottom", fontsize=6.5, color=col)
    ax.set_xticks(range(len(CELLS))); ax.set_xticklabels([CELL_LABELS[c] for c in CELLS], fontsize=6.8)
    ax.set_ylabel("fault-window forward tracking MSE (m/s)²")
    ax.set_title("Per seed (dots), cell mean (bar); × = fell, no primary", loc="left")
    ax.set_ylim(-0.0015, 0.034); ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    goals = [sum(1 for r in rows if r["cell"] == c and r["goal"]) for c in CELLS]
    falls = [sum(1 for r in rows if r["cell"] == c and r["fell"]) for c in CELLS]
    y = np.arange(len(CELLS))[::-1]
    ax.barh(y + 0.19, goals, 0.38, color=METHOD_COLORS["oracle"], label="reached the goal")
    ax.barh(y - 0.19, falls, 0.38, color="#b04a4a", label="fell")
    ax.set_yticks(y); ax.set_yticklabels([CELL_LABELS[c].replace("\n", ", ") for c in CELLS], fontsize=6.8)
    ax.set_xlim(0, 5.4); ax.set_xticks(range(6)); ax.set_xlabel(f"episodes of {len(seeds)}"); ax.set_title("Outcomes per cell", loc="left")
    ax.legend(loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Navigation batch G3-B2: 7 cells × 5 seeds, 1600 ticks, leg-gain fault from tick 200 to 900, declared telemetry",
                 fontsize=8.5, x=0.01, ha="left")
    fig.savefig(out / "g3_b2_cells.png"); fig.savefig(out / "g3_b2_cells.pdf")
    plt.close(fig)


def fig_b2_outcomes(out: Path, audit):
    plt = style()
    rows = _b2_rows(audit)
    seeds = sorted({r["seed"] for r in rows})
    fig, ax = plt.subplots(figsize=(6.5, 3.3), constrained_layout=True)
    ax.set_xlim(0, len(seeds)); ax.set_ylim(0, len(CELLS)); ax.axis("off")
    for i, c in enumerate(CELLS):
        y = len(CELLS) - 1 - i
        ax.text(-0.08, y + 0.5, CELL_LABELS[c].replace("\n", ", "), ha="right", va="center", fontsize=7.5, color=INK)
        for j, s in enumerate(seeds):
            r = next(r for r in rows if r["cell"] == c and r["seed"] == s)
            fill = "#e6f2e8" if r["goal"] else ("#fbeaea" if r["fell"] else "#f3f4f6")
            ax.add_patch(plt.Rectangle((j + 0.04, y + 0.06), 0.92, 0.88, facecolor=fill, edgecolor="#d1d5db", lw=0.8))
            if r["goal"]:
                txt, col = f"goal\n{r['ticks']} ticks", PALETTE["plant"][1]
            elif r["fell"]:
                txt, col = f"fell\ntick {r['fall_tick']}", PALETTE["evaluator"][1]
            else:
                txt, col = r["ticks"], QUIET
            ax.text(j + 0.5, y + 0.5, txt, ha="center", va="center", fontsize=7.0, color=col, linespacing=1.15)
    for j, s in enumerate(seeds):
        ax.text(j + 0.5, len(CELLS) + 0.12, f"seed {s}", ha="center", va="bottom", fontsize=7.5, color=INK)
    n_goal = sum(r["goal"] for r in rows); n_fall = sum(r["fell"] for r in rows)
    ax.set_title(f"All 35 episodes of G3-B2 (1600-tick horizon): {n_goal} reached the goal, {n_fall} fell, 0 contacts, 0 timeouts",
                 loc="left", fontsize=8.0, pad=14)
    fig.savefig(out / "g3_b2_outcomes.png"); fig.savefig(out / "g3_b2_outcomes.pdf")
    plt.close(fig)


def fig_seed44_frames(out: Path, videos: Path):
    """Stills from the seed-44 simulator videos: the three correction arms under the 0.55 gain fault."""
    plt = style()
    from PIL import Image
    arms = [("severe_none", "no correction\nfell at tick 286"),
            ("severe_gate", "frozen gate\nfell at tick 306"),
            ("severe_inverse", "bounded inverse\ngoal at tick 1322")]
    times = [2.0, 4.0, 5.5]  # seconds; the fault starts at 4.0 s (tick 200)
    fig, axes = plt.subplots(3, 4, figsize=(6.5, 4.3))
    fig.subplots_adjust(left=0.15, right=0.995, top=0.88, bottom=0.01, wspace=0.04, hspace=0.22)
    with tempfile.TemporaryDirectory() as td:
        for i, (arm, title) in enumerate(arms):
            mp4 = videos / f"s44_{arm}.mp4"
            n = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                                    "stream=nb_read_frames", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True).stdout.strip())
            frames = [min(int(t * 10), n - 1) for t in times] + [n - 1]
            labels = [f"t = {t:.1f} s" for t in times] + [f"last frame, t = {(n - 1) / 10:.1f} s"]
            for j, (k, lab) in enumerate(zip(frames, labels)):
                png = Path(td) / f"{arm}_{k}.png"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{k})", "-vframes", "1", str(png)], check=True)
                im = Image.open(png).crop((40, 30, 300, 225))
                ax = axes[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(lab, fontsize=6.6, pad=2)
            fig.text(0.01, axes[i, 0].get_position().y0 + axes[i, 0].get_position().height / 2, f"gain 0.55\n{title}",
                     ha="left", va="center", fontsize=6.6, color=INK, linespacing=1.3)
    fig.suptitle("Seed 44 of G3-B2, fixed external camera (320 × 240 at 10 fps); the fault starts at t = 4.0 s; the cylinder stands at x = 2.8 m",
                 fontsize=7.4, x=0.01, y=0.985, ha="left")
    fig.savefig(out / "g3_b2_seed44_frames.png"); fig.savefig(out / "g3_b2_seed44_frames.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- equations
EQUATIONS = {
    "policy": r"\pi:\; b_t=\bigl(\hat g_t,\,P_t,\,\overline{e^2}_t,\,\overline{|\phi|}_t,\,n_{\mathrm{valid},t},\,t-s_t\bigr)_{j=1\ldots 29}\;\longmapsto\;\delta_t\in[-0.20,\,0.20]^{29}\ \mathrm{rad}",
    "plant": r"\tau_{t,j}\;\approx\;g_{t,j}\,K_{p,j}\,\bigl(u_{t,j}-q_{t,j}\bigr)+\tau^{\mathrm{other}}_{t,j}",
    "rls_regressor": r"\phi_t=\tilde u_t-\tilde q_t,\qquad y_t=\frac{\tilde\tau_t}{K_p},\qquad e_t=y_t-\hat g_{t-1}\,\phi_t",
    "rls_update": r"k_t=\frac{P_{t-1}\,\phi_t}{\lambda+\phi_t^{2}P_{t-1}},\qquad \hat g_t=\operatorname{clip}_{[0.2,\,1.5]}\bigl(\hat g_{t-1}+k_t\,e_t\bigr),\qquad P_t=\frac{P_{t-1}-k_t\,\phi_t\,P_{t-1}}{\lambda}",
    "rls_stats": r"\overline{e^2}_t=0.9\,\overline{e^2}_{t-1}+0.1\,e_t^{2},\qquad \overline{|\phi|}_t=0.9\,\overline{|\phi|}_{t-1}+0.1\,|\phi_t|",
    "causal_position": r"\hat q_t=\tilde q_s+\tilde{\dot q}_s\,(t-s)\,\Delta t,\qquad s<t\ \text{the capture step of the newest released packet}",
    "correction": r"\Delta u_t=\Bigl(\frac{1}{\hat g_t}-1\Bigr)\bigl(r_t-\hat q_t\bigr)",
    "bound": r"\delta_t=\operatorname{slew}_{2\,\mathrm{rad/s}}\!\Bigl(\operatorname{clip}_{\pm 0.20\,\mathrm{rad}}(\Delta u_t)\Bigr),\qquad u^{\mathrm{eff}}_t=\operatorname{clip}_{\mathcal U}\bigl(r_t+\delta_t\bigr)",
    "gate": r"\text{apply }\Delta u_t\iff n_{\mathrm{valid}}\ge 10\;\wedge\;t-s\le 3\;\wedge\;\sqrt{\overline{e^2}_t}\le 0.02\;\wedge\;\overline{|\phi|}_t\ge 0.02\ \mathrm{rad}\;\wedge\;|\hat g_t-1|>0.10",
    "cost": r"\ell_t=\min\!\Bigl(\bigl\lVert v^{\mathrm{body}}_t-v^{\mathrm{cmd}}_t\bigr\rVert^{2},\;4.0\Bigr),\qquad J=\frac{1}{T-t_0}\sum_{t=t_0}^{T-1}\ell_t",
    "nav_primary": r"\mathrm{MSE}_{\mathrm{fwd}}=\frac{1}{700}\sum_{t=200}^{899}\bigl(v^{\mathrm{fwd}}_t-c^{\mathrm{fwd}}_t\bigr)^{2}",
    "identifiability": r"\tilde\tau_{t,j}\;\approx\;s_j\,g_{t,j}\,K_{p,j}\,\bigl(u_{t,j}-q_{t,j}\bigr)\qquad\Longrightarrow\qquad\text{only the product } s_j\,g_{t,j}\ \text{is identifiable}",
}

TEX = r"""\documentclass[11pt,preview,border=1pt]{standalone}
\usepackage{amsmath,amssymb}
\DeclareMathOperator{\clipop}{clip}
\begin{document}
\begin{minipage}{6.5in}\centering
\[ %s \]
\end{minipage}
\end{document}
"""


def render_equations(out: Path, dpi=300):
    eq_dir = out / "eq"; eq_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("pdflatex") is None or shutil.which("pdftoppm") is None:
        raise SystemExit("pdflatex and pdftoppm are required to typeset the equations")
    with tempfile.TemporaryDirectory() as td:
        for name, body in EQUATIONS.items():
            tex = Path(td) / f"{name}.tex"
            tex.write_text(TEX % body)
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=td, check=True,
                           capture_output=True)
            subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", f"{name}.pdf", f"{name}"], cwd=td, check=True)
            shutil.copy(Path(td) / f"{name}.png", eq_dir / f"{name}.png")
            shutil.copy(Path(td) / f"{name}.pdf", eq_dir / f"{name}.pdf")
    (eq_dir / "equations.json").write_text(json.dumps(EQUATIONS, indent=2) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("paper/figures"))
    ap.add_argument("--b2-audit", type=Path, default=Path("docs/adaptive_execution/reviews/g3_b2/claude_audit_20261129T195331Z_2da9b7.json"))
    ap.add_argument("--videos", type=Path, default=None, help="directory holding s44_<cell>.mp4 from the results branch")
    ap.add_argument("--only", default="", help="comma list: architecture,gate,b2,outcomes,frames,equations")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, args.only.split(",")))
    want = lambda k: not only or k in only
    if want("architecture"):
        fig_architecture(args.out)
    if want("gate"):
        fig_gate_flow(args.out)
    if args.b2_audit.exists():
        audit = json.loads(args.b2_audit.read_text())
        if want("b2"):
            fig_b2_cells(args.out, audit)
        if want("outcomes"):
            fig_b2_outcomes(args.out, audit)
    if args.videos and want("frames"):
        fig_seed44_frames(args.out, args.videos)
    if want("equations"):
        render_equations(args.out)
    print("report figures written to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
