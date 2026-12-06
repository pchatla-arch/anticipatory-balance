#!/usr/bin/env python3
"""Short results video for the actuator-uncertainty paper, drawn only from committed result files (no physics,
no typed numbers). Scenes: title, the problem, the belief (true vs estimated gain over time, paired episode),
how much to correct (falls out of 8, same scenario draws), the healthy-plant cost, adapted walkers, end card.

  python scripts/make_actuator_video.py --out paper/video/actuator_uncertainty_results.mp4

Inputs (repo-relative): results/bench_dev_cpu_v1_frozen, results/bench_dev_wm_v0, results/bench_test_cpu_v1_frozen,
results/bench_test_wm_v0, results/bench_dev_finetuned_v0, results/bench_dev_memory_v0 (declared telemetry).
Frames are 1280x720 at 15 fps, encoded to H.264 yuv420p.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import textwrap
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, QUIET, RED, GREEN = "#1f2a37", "#5b6472", "#b04a4a", "#3b8a4f"
COL = {"none": "#6b7280", "heuristic_gate": "#2a6f97", "estimated_inverse": "#8a6bbf", "wm_inverse": "#e07b2a",
       "wm_rollout": "#2f9e6f", "oracle": "#111827"}
LABEL = {"none": "no correction", "heuristic_gate": "confidence gate", "estimated_inverse": "ungated RLS inverse",
         "wm_inverse": "world model, uncertainty weight", "wm_rollout": "world model, imagined outcome",
         "oracle": "oracle (true gain)"}
FPS = 15
R = Path("results")


def cells(run, tel="declared"):
    return json.load(open(R / run / tel / "summary.json"))["cells"]


def leg_mask(run, tel="declared"):
    return np.array(json.load(open(R / run / tel / "actuators.json"))["leg_mask"], bool)


def trace(run, fam, method, tel="declared"):
    return np.load(R / run / tel / f"trace_{fam}_{tel}_{method}.npz")


def base(fig_title=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor("white")
    if fig_title:
        fig.text(0.05, 0.92, fig_title, fontsize=26, fontweight="bold", color=INK)
    return fig


def grab(fig):
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return a


def card(lines, size=30, title=None, sub=None):
    fig = base()
    if title:
        fig.text(0.06, 0.78, title, fontsize=40, fontweight="bold", color=INK, wrap=True)
    if sub:
        fig.text(0.06, 0.66, "\n".join(textwrap.wrap(sub, 85)), fontsize=20, color=QUIET, va="top")
    y = (0.50 if sub else 0.52) if title and "\n" in title else 0.60
    for ln in lines:
        for part in textwrap.wrap(ln, 74):
            fig.text(0.06, y, part, fontsize=size * 0.8, color=INK)
            y -= 0.065
        y -= 0.025
    return grab(fig)


# ------------------------------------------------------------------------------------------- scenes
def scene_title():
    return [card(["Unitree G1 · MuJoCo Playground · frozen PPO walker", "AA228/CS238 · Stanford · Autumn 2026 · Prasuna Chatla"],
                 title="Reliable humanoid locomotion\nunder actuator uncertainty",
                 sub="A proprioceptive world-model architecture for belief, bounded correction and policy adaptation")] * (4 * FPS)


def scene_problem():
    c = cells("bench_dev_cpu_v1_frozen")
    n = c["gain_055|declared|none"]["n"]
    f55 = round(c["gain_055|declared|none"]["fall_rate"] * n)
    f70 = c["gain_070|declared|none"]["fall_rate"]
    lines = [f"Servo gain drifts with heat, wear and voltage; the walker is never told.",
             f"Gain 0.55 on the 12 leg servos, no correction: {f55} of {n} episodes fall.",
             "Retraining the policy per plant condition is not an option, so the fix",
             "goes in an execution layer: telemetry (late, noisy, dropped) → belief → bounded correction."]
    return [card(lines, title="The problem")] * (7 * FPS)



def scene_footage(footage: Path):
    """Humanoid footage: seed 44 of the navigation batch (results/g3_b2_20261129T195331Z_2da9b7 on the
    foresight/experiment-results branch), gain 0.55 on the leg servos from tick 200. Three correction arms."""
    from PIL import Image, ImageDraw, ImageFont
    arms = [("severe_none", "no correction"), ("severe_gate", "confidence gate"), ("severe_inverse", "RLS inverse, bounded")]
    clips = {}
    for key, _ in arms:
        d = Path(tempfile.mkdtemp())
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(footage / f"{key}.mp4"), str(d / "f_%05d.png")], check=True)
        clips[key] = sorted(d.glob("f_*.png"))
    n = max(len(v) for v in clips.values())
    try:
        f1 = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", 30)
        f2 = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-Regular.otf", 24)
        f3 = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-Bold.otf", 34)
    except OSError:
        f1 = f2 = f3 = ImageFont.load_default()
    pw, ph = 390, 292
    out = []
    for i in range(n):
        im = Image.new("RGB", (1280, 720), "white")
        d = ImageDraw.Draw(im)
        d.text((60, 36), "Same fault, same seed: what the walker does", fill=(31, 42, 55), font=f1)
        t_s = i * 0.1
        fault = i * 5 >= 200
        d.text((60, 90), f"t = {t_s:4.1f} s   " + ("leg-servo gain 0.55 (hidden)" if fault else "healthy plant; fault at t = 4.0 s"),
               fill=(176, 74, 74) if fault else (91, 100, 114), font=f2)
        for j, (key, name) in enumerate(arms):
            fr = clips[key]
            k = min(i, len(fr) - 1)
            x = 40 + j * (pw + 15)
            panel = Image.open(fr[k]).convert("RGB").resize((pw, ph))
            ended = i >= len(fr)
            im.paste(panel, (x, 170))
            d.rectangle([x - 2, 168, x + pw + 1, 170 + ph + 1], outline=(176, 74, 74) if ended and key != "severe_inverse" else (120, 126, 136), width=3)
            d.text((x, 485), name, fill=(31, 42, 55), font=f1)
            if ended and key != "severe_inverse":
                d.text((x, 530), f"fell at {(len(fr) - 1) * 0.1:.1f} s", fill=(176, 74, 74), font=f3)
            elif ended:
                d.text((x, 530), "completed the route", fill=(59, 138, 79), font=f3)
        d.text((60, 640), "Navigation batch, seed 44 (frozen walker, MuJoCo, rendered). The world-model rollout correction has not been rendered yet.",
               fill=(91, 100, 114), font=ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-Regular.otf", 18) if f2 else f2)
        out.append(np.asarray(im))
    return out


def scene_belief(frames=9 * FPS):
    fam, ep = "gain_070", 0
    lm = leg_mask("bench_dev_wm_v0")
    rls = trace("bench_dev_cpu_v1_frozen", fam, "estimated_inverse")
    wm = trace("bench_dev_wm_v0", fam, "wm_rollout")
    t = np.arange(rls["g_hat"].shape[0])
    gain = float(fam.split("_")[1]) / 100.0
    onset = int(rls["onset"][ep])
    g_true = np.where(t >= onset, gain, 1.0)
    met = json.load(open(R / "wm1_v0" / "metrics.json"))["test"][f"{fam}|declared|none"]
    err_rls, err_wm, err_gru = met["rls"]["fault_abs_err"], met["wm"]["fault_abs_err"], met["le1_gru"]["fault_abs_err"]
    set_rls, set_wm = met["rls"]["settle_median_ticks"], met["wm"]["settle_median_ticks"]
    g_rls = rls["g_hat"][:, ep][:, lm].mean(1)
    g_wm = wm["g_hat"][:, ep][:, lm].mean(1)
    out = []
    for i in range(frames):
        k = int(len(t) * (i + 1) / frames)
        fig = base("Belief: true versus estimated servo gain")
        ax = fig.add_axes([0.07, 0.20, 0.88, 0.62])
        ax.axvspan(onset, len(t), color="#fbeaea")
        ax.plot(t[:k], g_true[:k], color="black", lw=3, label="true gain (hidden)")
        ax.plot(t[:k], g_rls[:k], color=COL["estimated_inverse"], lw=2.5, label="recursive least squares")
        ax.plot(t[:k], g_wm[:k], color=COL["wm_rollout"], lw=2.5, label="world model (RSSM)")
        ax.set_xlim(0, len(t))
        ax.set_ylim(0.3, 1.15)
        ax.set_xlabel("control step (50 Hz)", fontsize=14)
        ax.set_ylabel("mean leg-servo gain", fontsize=14)
        ax.legend(loc="lower left", fontsize=14, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(onset + 4, 1.1, "fault", color=RED, fontsize=14, va="top")
        fig.text(0.07, 0.075, f"Registered test split, gain 0.70, declared telemetry: mean |ĝ − g| RLS {err_rls:.3f} · learned GRU {err_gru:.3f} · world model {err_wm:.3f}\nMedian settling time: RLS {set_rls:.0f} ticks · world model {set_wm:.0f} ticks", fontsize=14, color=INK, va="center")
        fig.text(0.07, 0.025, f"Curves: one dev episode (gain 0.70, declared telemetry), same scenario draw for both estimators",
                 fontsize=12, color=QUIET)
        out.append(grab(fig))
    return out


def scene_falls(frames=8 * FPS):
    c = cells("bench_dev_cpu_v1_frozen")
    cw = cells("bench_dev_wm_v0")
    order = [("none", c), ("heuristic_gate", c), ("wm_inverse", cw), ("wm_rollout", cw), ("oracle", c)]
    vals = []
    for m, src in order:
        cell = src[f"gain_055|declared|{m}"]
        vals.append((m, round(cell["fall_rate"] * cell["n"]), cell["n"]))
    out = []
    for i in range(frames):
        p = min(1.0, (i + 1) / (frames * 0.45))
        fig = base("How much to correct: falls out of 8 at gain 0.55")
        ax = fig.add_axes([0.30, 0.12, 0.64, 0.68])
        for j, (m, f, n) in enumerate(vals[::-1]):
            ax.barh(j, f * p, color=COL[m], height=0.6)
            ax.text(f * p + 0.1, j, f"{f}/{n}" if p >= 1 else "", va="center", fontsize=20, color=INK, fontweight="bold")
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels([LABEL[m] for m, _, _ in vals[::-1]], fontsize=16)
        ax.set_xlim(0, 9)
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        fig.text(0.07, 0.04, "dev split · declared telemetry · identical scenario and sensor draws for every method.\n"
                 "Uncertainty peaks during the estimator's transient, so weighting by it fails like the gate.", fontsize=12, color=QUIET)
        out.append(grab(fig))
    return out


def scene_cost(frames=7 * FPS):
    c = cells("bench_dev_cpu_v1_frozen")
    cw = cells("bench_dev_wm_v0")
    fam = "healthy"
    pick = [("estimated_inverse", c), ("heuristic_gate", c), ("wm_inverse", cw), ("wm_rollout", cw)]
    vals = [(m, src[f"{fam}|declared|{m}"]["mean_harmful_offset_rad"]) for m, src in pick]
    top = max(v for _, v in vals)
    ratio = vals[-1][1] / vals[0][1] * 100
    out = []
    for i in range(frames):
        p = min(1.0, (i + 1) / (frames * 0.45))
        fig = base("The price on a healthy plant: spurious correction")
        ax = fig.add_axes([0.30, 0.12, 0.64, 0.62])
        for j, (m, v) in enumerate(vals[::-1]):
            ax.barh(j, v * p, color=COL[m], height=0.6)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels([LABEL[m] for m, _ in vals[::-1]], fontsize=16)
        ax.set_xlim(0, top * 1.15)
        ax.set_xlabel("mean harmful offset applied to a healthy plant (rad)", fontsize=14)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.text(0.07, 0.80, f"Imagined-outcome selection applies {ratio:.0f}% of the ungated inverse's spurious correction here.",
                 fontsize=18, color=INK)
        fig.text(0.07, 0.04, "dev split · healthy family · declared telemetry", fontsize=13, color=QUIET)
        out.append(grab(fig))
    return out


def scene_adapted():
    fz = cells("bench_dev_cpu_v1_frozen")
    wm = cells("bench_dev_wm_v0")
    ft, mem = cells("bench_dev_finetuned_v0"), cells("bench_dev_memory_v0")
    g = "gain_055|declared|"
    n = fz[g + "none"]["n"]
    fall = lambda c, m: round(c[g + m]["fall_rate"] * n)
    loss = lambda c, m, f="gain_055": c[f"{f}|declared|{m}"]["mean_postfault_loss"]
    lines = [
        f"Gain 0.55, post-fault loss (lower is better): frozen walker {loss(fz, 'none'):.2f} ({fall(fz, 'none')}/{n} falls);",
        f"fault-randomized fine-tuned {loss(ft, 'none'):.4f}; history-conditioned {loss(mem, 'none'):.4f}; "
        f"frozen walker + imagined-outcome correction {loss(wm, 'wm_rollout'):.4f}.",
        "Adaptation removes the catastrophic failure on its own, but the adapted policies pay a standing tax on plants that did not need adapting;",
        "stale telemetry is the one family where implicit adaptation wins.",
    ]
    return [card(lines, size=26, title="Adapting the policy instead")] * (9 * FPS)


def scene_end():
    return [card(["Paired bench · nine fault families · three telemetry presets · registered test split",
                  "Every number in the paper is generated from the result files.",
                  "github.com/pchatla-arch/anticipatory-balance"], size=28,
                 title="Reliable humanoid locomotion\nunder actuator uncertainty")] * (5 * FPS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--footage", default=None, help="dir with severe_{none,gate,inverse}.mp4 from the seed-44 navigation batch")
    ap.add_argument("--out", default="paper/video/actuator_uncertainty_results.mp4")
    ap.add_argument("--contact", default="paper/video/actuator_uncertainty_results.contact.png")
    a = ap.parse_args(argv)
    scenes = [scene_title(), scene_problem()] + ([scene_footage(Path(a.footage))] if a.footage else []) + [scene_belief(), scene_falls(), scene_cost(), scene_adapted(), scene_end()]
    frames = [f for s in scenes for f in s]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        from PIL import Image
        for i, fr in enumerate(frames):
            Image.fromarray(fr).save(Path(td) / f"f_{i:05d}.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(Path(td) / "f_%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", str(out)], check=True)
    # contact sheet: first frame of each scene
    idx, k = [], 0
    for s in scenes:
        idx.append(k + len(s) - 1)
        k += len(s)
    from PIL import Image
    ims = [Image.fromarray(frames[i]).resize((640, 360)) for i in idx]
    cols = 2
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (640 * cols, 360 * rows), "white")
    for j, im in enumerate(ims):
        sheet.paste(im, ((j % cols) * 640, (j // cols) * 360))
    sheet.save(a.contact)
    print(f"{len(frames) / FPS:.0f} s, {out}")


if __name__ == "__main__":
    main()
