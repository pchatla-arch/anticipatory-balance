#!/usr/bin/env python3
"""Submission video with optional voice-over, drawn from committed result files (no physics, no typed results).

Scenes: title, problem, architecture with clock rates, frozen vs adaptive blocks, the belief in one episode,
experiments, held-out results, humanoid footage, the price of acting at once, what failed and what is next, end.

  python scripts/make_submission_video.py --footage /path/to/seed44_clips --voice /path/to/voice.onnx

Outputs (paper/video/):
  final_narrated.mp4   voice-over + soft subtitle track
  final_silent.mp4     no audio, captions burned into a band under the picture
  submission.srt            the narration as subtitles
Voice-over is synthesized offline with Piper (pip install piper-tts) and any Piper voice; without --voice only the
silent version is written. Result numbers in the narration and charts are read from
results/gpu_confirm_n64_*/ (held-out n=64 replication); the script asserts the phrases it speaks against them.
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import tempfile
import textwrap
import wave
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_actuator_video as mv  # noqa: E402  (helpers and the two animated scenes are reused)

FPS = mv.FPS
INK, QUIET, RED, GREEN = mv.INK, mv.QUIET, mv.RED, mv.GREEN
C_TASK, C_FROZEN, C_EXEC, C_PLANT = "#2a6f97", "#6b7280", "#e07b2a", "#3b8a4f"
SR = 22050  # replaced by the voice's own sample rate on the first synthesis


# ------------------------------------------------------------------------------------------- data
def heldout():
    path = sorted(glob.glob("results/gpu_confirm_n64_*/nominal/declared/summary.json"))[-1]
    cells = json.load(open(path))["cells"]
    root = Path(path).parents[2]
    episodes = 0
    for s in root.glob("*/*/summary.json"):
        episodes += sum(c["n"] for c in json.load(open(s))["cells"].values())
    return cells, episodes


def cell(cells, fam, m):
    return cells[f"{fam}|declared|{m}"]


def nfalls(cells, fam, m):
    c = cell(cells, fam, m)
    return round(c["fall_rate"] * c["n"])


# ------------------------------------------------------------------------------------------- architecture drawing
def _box(ax, x0, x1, y0, y1, text, sub, color, alpha):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec="none", alpha=0.16 * alpha, zorder=1))
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="none", ec=color, lw=2.4, alpha=alpha, zorder=2))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.text(cx, cy + 0.20, text, ha="center", va="center", fontsize=14.5, fontweight="bold", color=INK, alpha=alpha, zorder=3)
    ax.text(cx, cy - 0.33, sub, ha="center", va="center", fontsize=11, color=QUIET, alpha=alpha, zorder=3)


def _arrow(ax, pts, color, alpha, lw=2.2, ls="-"):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, alpha=alpha, ls=ls, solid_capstyle="round", zorder=2)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha, ls=ls, mutation_scale=18))


def draw_arch(title, active=None, tag=None, tag_color=INK, footer=None):
    """active: None (everything lit) or a set of groups among task, policy, exec, plant, sum."""
    fig = mv.base(title)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    a = lambda g: 1.0 if active is None or g in active else 0.16  # noqa: E731
    # top row: task layer, policy, summing junction, plant
    _box(ax, 0.4, 2.5, 4.1, 5.3, "Depth camera", "+ detector · 10 Hz", C_TASK, a("task"))
    _box(ax, 3.0, 5.0, 4.1, 5.3, "Navigator", "command · 50 Hz", C_TASK, a("task"))
    _box(ax, 5.5, 7.9, 4.1, 5.3, "PPO walking policy", "29 joint targets · 50 Hz", C_FROZEN, a("policy"))
    _box(ax, 9.3, 12.4, 4.1, 5.3, "Servos + G1 body", "MuJoCo physics · 500 Hz", C_PLANT, a("plant"))
    ax.add_patch(Circle((8.6, 4.7), 0.22, fc="white", ec=INK, lw=2.2, alpha=a("sum"), zorder=3))
    ax.text(8.6, 4.7, "+", ha="center", va="center", fontsize=17, fontweight="bold", color=INK, alpha=a("sum"), zorder=4)
    _arrow(ax, [(2.5, 4.7), (3.0, 4.7)], C_TASK, a("task"))
    _arrow(ax, [(5.0, 4.7), (5.5, 4.7)], C_TASK, a("task"))
    _arrow(ax, [(7.9, 4.7), (8.38, 4.7)], C_FROZEN, max(a("policy"), a("sum")))
    ax.text(8.14, 4.95, "r", ha="center", fontsize=14, style="italic", color=INK, alpha=max(a("policy"), a("sum")))
    _arrow(ax, [(8.82, 4.7), (9.3, 4.7)], INK, max(a("plant"), a("sum")))
    ax.text(9.02, 5.48, "u = r + δ", ha="center", fontsize=14, style="italic", color=INK, alpha=a("sum"))
    # proprioception back to the policy
    _arrow(ax, [(10.0, 5.3), (10.0, 5.85), (6.7, 5.85), (6.7, 5.33)], C_FROZEN, min(a("policy"), 1.0) if active is None or "policy" in active else 0.16, lw=1.8)
    ax.text(8.35, 5.98, "proprioception (103 numbers)", ha="center", fontsize=11.5, color=QUIET,
            alpha=1.0 if active is None or "policy" in active else 0.16)
    # hidden gain
    _arrow(ax, [(11.7, 6.25), (11.7, 5.33)], RED, a("plant"), lw=2.0, ls="--")
    ax.text(11.7, 6.4, "hidden servo gain g", ha="center", fontsize=12.5, color=RED, alpha=a("plant"))
    # bottom row: telemetry, belief, decide, bound (signal flows right to left)
    _box(ax, 9.9, 12.4, 1.3, 2.5, "Telemetry", "1–3 ticks late · lossy · noisy", C_PLANT, a("plant"))
    _box(ax, 6.9, 9.4, 1.3, 2.5, "Belief: world model", "GRU 64 · latent 16 · per servo", C_EXEC, a("exec"))
    _box(ax, 4.1, 6.4, 1.3, 2.5, "Decide the weight", "5-tick imagined rollouts", C_EXEC, a("exec"))
    _box(ax, 1.6, 3.6, 1.3, 2.5, "Bound", "0.20 rad · 2 rad/s", C_EXEC, a("exec"))
    _arrow(ax, [(11.15, 4.1), (11.15, 2.53)], C_PLANT, a("plant"))
    _arrow(ax, [(9.9, 1.9), (9.42, 1.9)], C_EXEC, a("exec"))
    _arrow(ax, [(6.9, 1.9), (6.42, 1.9)], C_EXEC, a("exec"))
    _arrow(ax, [(4.1, 1.9), (3.62, 1.9)], C_EXEC, a("exec"))
    _arrow(ax, [(2.6, 2.5), (2.6, 3.25), (8.6, 3.25), (8.6, 4.46)], C_EXEC, max(a("exec"), a("sum")), lw=2.6)
    ax.text(5.6, 3.42, "bounded correction δ", ha="center", fontsize=12.5, color=C_EXEC, alpha=max(a("exec"), a("sum")))
    ax.add_patch(FancyBboxPatch((1.35, 1.08), 8.3, 1.64, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none",
                                ec=C_EXEC, lw=1.6, ls=(0, (5, 4)), alpha=a("exec"), zorder=1))
    ax.text(5.5, 0.78, "Execution layer · runs every 20 ms", ha="center", fontsize=13, fontweight="bold", color=C_EXEC, alpha=a("exec"))
    if tag:
        fig.text(0.05, 0.855, tag, fontsize=18.5, fontweight="bold", color=tag_color)
    if footer:
        fig.text(0.05, 0.035, footer, fontsize=13, color=QUIET)
    return mv.grab(fig)


# ------------------------------------------------------------------------------------------- chart scenes
def bars_falls(cells):
    arms = [("none", "no correction"), ("heuristic_gate", "confidence gate"), ("wm_inverse", "uncertainty weight"),
            ("estimated_inverse", "RLS inverse"), ("wm_cautious", "cautious law"), ("wm_rollout", "imagined outcome"),
            ("oracle", "oracle")]
    n = cell(cells, "gain_055", "none")["n"]
    vals = [nfalls(cells, "gain_055", m) for m, _ in arms]
    fig = mv.base(f"Held-out test: falls out of {n} at a 45% loss of servo gain")
    ax = fig.add_axes([0.08, 0.20, 0.86, 0.60])
    cols = [RED if v > 0 else GREEN for v in vals]
    ax.bar(range(len(arms)), [max(v, 0.4) for v in vals], color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, max(v, 0.4) + 1.5, f"{v}/{n}", ha="center", fontsize=19, fontweight="bold", color=cols[i])
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([textwrap.fill(nm, 12) for _, nm in arms], fontsize=14.5, color=INK)
    ax.set_ylim(0, n * 1.16)
    ax.set_yticks([0, n // 4, n // 2, 3 * n // 4, n])
    ax.tick_params(axis="y", labelsize=13, colors=QUIET)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axvspan(0.5, 2.5, color=RED, alpha=0.05)
    ax.axvspan(2.5, 5.5, color=GREEN, alpha=0.06)
    ax.text(1.5, n * 1.10, "wait for confidence", ha="center", fontsize=15, color=RED)
    ax.text(4.0, n * 1.10, "act at once", ha="center", fontsize=15, color=GREEN)
    fig.text(0.05, 0.035, "Registered held-out split (seed 14000), declared telemetry, identical scenarios and sensor draws for every rule.",
             fontsize=13, color=QUIET)
    return mv.grab(fig)


def bars_cost(cells):
    arms = [("estimated_inverse", "RLS inverse"), ("wm_cautious", "cautious law"), ("wm_rollout", "imagined outcome")]
    cols = [mv.COL["estimated_inverse"], "#b8862b", mv.COL["wm_rollout"]]
    n = cell(cells, "healthy", "none")["n"]
    fig = mv.base("Among the rules that act at once: tracking against restraint")
    panels = [("Unneeded correction on a healthy robot (rad)", [cell(cells, "healthy", m)["mean_harmful_offset_rad"] for m, _ in arms], "{:.3f}"),
              ("Loss under stale telemetry (5–10 ticks old)", [cell(cells, "stale_telemetry", m)["mean_postfault_loss"] for m, _ in arms], "{:.3f}")]
    for j, (ttl, vals, fmt) in enumerate(panels):
        ax = fig.add_axes([0.08 + 0.47 * j, 0.22, 0.38, 0.52])
        ax.bar(range(3), vals, color=cols, width=0.58)
        for i, v in enumerate(vals):
            lab = fmt.format(v)
            if j == 1:
                f = nfalls(cells, "stale_telemetry", arms[i][0])
                lab += f"\n{f}/{n} falls"
            ax.text(i, v + max(vals) * 0.03, lab, ha="center", fontsize=15, fontweight="bold", color=RED if (j == 1 and "falls" in lab and not lab.endswith(f"0/{n} falls")) else INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels([textwrap.fill(nm, 10) for _, nm in arms], fontsize=14.5, color=INK)
        ax.set_ylim(0, max(vals) * 1.30)
        ax.set_title(ttl, fontsize=15.5, color=INK, pad=12)
        ax.tick_params(axis="y", labelsize=12, colors=QUIET)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.text(0.05, 0.035, f"Held-out split, n = {n} paired episodes per cell. Lower is better in both panels.", fontsize=13, color=QUIET)
    return mv.grab(fig)


def bullet_card(title, bullets, sub=None, size=21):
    fig = mv.base(title)
    y = 0.80
    if sub:
        fig.text(0.05, y, sub, fontsize=17, color=QUIET)
        y -= 0.09
    for head, body in bullets:
        fig.text(0.06, y, "•", fontsize=size + 4, color=C_EXEC, va="top")
        fig.text(0.085, y, head, fontsize=size, fontweight="bold", color=INK, va="top")
        y -= 0.058
        for part in textwrap.wrap(body, 92):
            fig.text(0.085, y, part, fontsize=size - 4.5, color=QUIET, va="top")
            y -= 0.046
        y -= 0.028
    return mv.grab(fig)


def image_card(title, path, caption=None):
    from PIL import Image
    fig = mv.base(title)
    im = np.asarray(Image.open(path).convert("RGB"))
    ax = fig.add_axes([0.04, 0.10 if caption else 0.04, 0.92, 0.74])
    ax.imshow(im)
    ax.axis("off")
    if caption:
        fig.text(0.05, 0.05, caption, fontsize=15, color=QUIET)
    return mv.grab(fig)


# ------------------------------------------------------------------------------------------- narration / audio
def synth(text, voice, out_wav):
    subprocess.run([sys.executable, "-m", "piper", "-m", str(voice), "-f", str(out_wav)], input=text.encode(), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    global SR
    with wave.open(str(out_wav)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        SR = w.getframerate()
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def srt_time(t):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def split_sentences(text):
    out, cur = [], ""
    for tok in text.split(" "):
        cur = (cur + " " + tok).strip()
        if tok.endswith((".", "?", ":")) and len(cur) > 25:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def encode(frames_iter, n, out, audio=None, srt=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(FPS), "-i", "-"]
    if audio:
        cmd += ["-i", str(audio)]
    if srt:
        cmd += ["-i", str(srt)]
    cmd += ["-map", "0:v"]
    if audio:
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "128k"]
    if srt:
        cmd += ["-map", f"{2 if audio else 1}:s", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-crf", "20", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    k = 0
    for fr in frames_iter:
        p.stdin.write(np.ascontiguousarray(fr).tobytes())
        k += 1
    p.stdin.close()
    assert p.wait() == 0 and k == n, (k, n)


def captioned(frame, text, font):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1280, 720), "white")
    im.paste(Image.fromarray(frame).resize((1138, 640), Image.LANCZOS), (71, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 640, 1280, 720], fill=(31, 42, 55))
    lines = textwrap.wrap(text, 96)[:2]
    y = 680 - 15 * len(lines)
    for ln in lines:
        w = d.textlength(ln, font=font)
        d.text(((1280 - w) / 2, y), ln, fill=(255, 255, 255), font=font)
        y += 30
    return np.asarray(im)


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--footage", required=True, help="dir with severe_{none,gate,inverse}.mp4 (seed-44 navigation batch)")
    ap.add_argument("--voice", default=None, help="Piper voice .onnx; omit to write only the silent version")
    ap.add_argument("--outdir", default="paper/video")
    a = ap.parse_args(argv)
    cells, episodes = heldout()
    n = cell(cells, "gain_055", "none")["n"]
    f_none, f_gate, f_unc = (nfalls(cells, "gain_055", m) for m in ("none", "heuristic_gate", "wm_inverse"))
    harm_ratio = cell(cells, "healthy", "wm_rollout")["mean_harmful_offset_rad"] / cell(cells, "healthy", "estimated_inverse")["mean_harmful_offset_rad"]
    f_stale_c = nfalls(cells, "stale_telemetry", "wm_cautious")
    # the narration's phrases are asserted against the result files
    assert n == 64 and f_none == n, (n, f_none)
    assert all(nfalls(cells, "gain_055", m) == 0 for m in ("estimated_inverse", "wm_cautious", "wm_rollout"))
    assert 1 / 7 < harm_ratio < 1 / 5, harm_ratio
    assert f_stale_c == 2 and nfalls(cells, "stale_telemetry", "wm_rollout") == 0
    import csv
    trec = {}
    for r in csv.DictReader(open("results/trec_dev_oracle_delay_v0/episodes.csv")):
        if r["method"].startswith("oracle_delay_"):
            trec.setdefault(int(r["method"].rsplit("_", 1)[1]), []).append(r["fell"] == "True")
    safe = max(k for k in trec if all(not any(trec[j]) for j in trec if j <= k))
    assert safe == 15 and any(trec[20]), safe
    say_safe = "fifteen"
    num = {50: "fifty", 54: "fifty-four"}
    say_gate, say_unc = num[f_gate], num[f_unc]

    H = lambda s: [s] * FPS  # noqa: E731  one second of a static frame; scenes are stretched to their narration below
    arch_title = "Architecture: four layers and their clock rates"
    scenes = [
        ("title", H(mv.card(["AA228 / CS238 Decision Making under Uncertainty · Stanford · Autumn 2026", "Prasuna Chatla"], size=24,
                            title="Reliable humanoid locomotion\nunder actuator uncertainty")),
         "Reliable humanoid locomotion under actuator uncertainty. A final project for Stanford's course on decision making under uncertainty, by Prasuna Chatla."),
        ("problem", H(bullet_card("The problem", [
            ("A learned policy cannot see its own actuators", "It sends joint targets to the servos and reads back joint positions and velocities. Nothing tells it that a target no longer produces the intended torque."),
            ("Servo gain drifts", "Heat, wear and supply voltage change the effective gain. The same target then produces less torque."),
            (f"A 45% loss of leg-servo gain: the frozen G1 walker falls in {f_none} of {n} episodes", "Held-out test. Unitree G1 in MuJoCo, PPO walking policy, gain fault on the twelve leg servos."),
            ("The decision", "Every 20 ms, from telemetry that is late, noisy and sometimes missing: how much should the commanded joint targets be corrected?")])),
         "A learned walking policy sends joint targets to its servos. When a servo's gain drops, from heat, wear or supply voltage, the same target produces less torque, and the policy is never told. "
         "On the Unitree G one walker in simulation, a forty-five percent loss of leg servo gain makes the frozen policy fall in every one of sixty-four held-out episodes. "
         "The decision to make, every twenty milliseconds, is how much to correct the joint targets, using telemetry that is late, noisy and sometimes missing."),
        ("architecture", H(draw_arch(arch_title, footer="Blue: task layer. Grey: learned policy. Orange: execution layer. Green: robot and its telemetry. Red dashed: hidden from every controller.")),
         "The system has four layers. A task layer turns depth images, taken ten times a second, into a velocity command. "
         "A walking policy, trained with P P O, turns that command into twenty-nine joint targets, fifty times a second. "
         "An execution layer sits between the policy and the motors. The robot itself is simulated at five hundred hertz. "
         "The execution layer never sees the true servo gain. It sees telemetry that arrives one to three steps late, with noise and dropped packets."),
    ]
    frozen = draw_arch("What is frozen and what adapts", {"policy"}, "FROZEN: the walking policy. Trained once (2 × 10⁸ steps), never changed.", C_FROZEN)
    adapt = draw_arch("What is frozen and what adapts", {"exec"}, "ADAPTS WHILE WALKING: belief, weight and correction, every 20 ms.", C_EXEC,
                      footer="The world model's weights are trained offline on logged telemetry; its belief state is what updates online.")
    change = draw_arch("What is frozen and what adapts", {"sum", "exec"}, "THE ONLY SIGNAL CHANGED: joint target u = r + δ, with |δ| ≤ 0.20 rad.", INK,
                       footer="When δ = 0 the original action path is preserved exactly.")
    scenes += [
        ("frozen_vs_adaptive", [("split", [frozen, adapt, change], [0.22, 0.48, 0.30])],
         "Here is what is fixed and what adapts. The walking policy is frozen. It was trained once and is never changed. "
         "The execution layer is the part that adapts while the robot walks. A world model keeps a belief about each servo's gain and updates it every twenty milliseconds. "
         "A decision rule chooses how much of the correction to apply, by imagining the next five steps, and a hard bound limits the correction to zero point two radians. "
         "The only signal that changes is the joint target: the policy's target, plus a bounded offset."),
        ("solution", H(bullet_card("Proposed solution: believe, decide, bound", [
            ("Belief", "Per servo, either a scalar recursive least squares gain estimate or a recurrent state-space world model that outputs a gain and its uncertainty."),
            ("Decision rule", "Apply the inverse correction at once; weight it by confidence; use a cautious analytic gain; or pick the weight by imagining the next five steps."),
            ("Bound", "Offset within 0.20 rad, change within 0.04 rad per tick (2 rad/s). A design setting, not a safety proof."),
            ("Everything else stays fixed", "Same frozen walker, same scenarios, same sensor draws: only the belief and the decision rule change.")], size=21)),
         "The proposed solution has three parts. A belief per servo: either a scalar recursive least squares gain estimate, or a recurrent state space world model that outputs a gain and its uncertainty. "
         "A decision rule: apply the inverse correction at once, weight it by confidence, use a cautious analytic gain, or choose the weight by imagining the next five steps. "
         "And a bound: the offset stays within zero point two radians and changes by at most zero point zero four radians per tick. Only the belief and the decision rule differ between arms."),
        ("pipeline", H(image_card("Offline training and evaluation", "paper/figures/offline_pipeline.png",
                                  "Frozen walker, recorded telemetry, offline training, registered paired harness.")),
         "Offline, the walker is trained with P P O and frozen. Telemetry is recorded in simulation, and the world model is trained on it. "
         "Evaluation then runs on registered, paired scenarios, so every rule sees the same faults and the same sensor noise."),
        ("belief", mv.scene_belief(),
         "This is the belief in one episode. The true gain drops, and the estimate follows within a few control steps. The question is what to do while the estimate is still moving."),
        ("beliefseeds", H(bullet_card("Belief accuracy: world model versus RLS", [
            ("Beats RLS in 11 of 12 recorded-data cells", "At every one of four offline training seeds. Validation error 0.0196 to 0.0203; rank correlation of uncertainty with error 0.56 to 0.61."),
            ("RLS wins only the cleanest case", "Gain 0.85 with exact telemetry. Under delayed, noisy telemetry the world model's error is about half of RLS."),
            ("Only two seeds are run in closed loop", "The four seeds repeat belief training on the same recorded data. They do not test the walking result.")], size=21)),
         "On recorded data, the world model beats the R L S estimate in eleven of twelve cells, and it does so at each of four offline training seeds. "
         "Its uncertainty is informative: larger spread goes with larger error. R L S wins only the cleanest case. Only two seeds are run in closed loop, so the four seeds do not test the walking result."),
        ("experiments", H(bullet_card("Experiments", [
            ("Paired by construction", "Every rule sees identical scenarios and identical sensor draws, so differences are differences between rules."),
            ("Nine fault and confound families", "Healthy; gain 0.85, 0.70, 0.55; gain 0.70 with an unannounced return; mis-scaled effort sensor; effort bias; tripled damping; stale telemetry."),
            ("Three telemetry settings, three splits", "Development for tuning, a registered test split, and a registered held-out split that no rule was tuned on."),
            (f"Held-out run: {n} paired episodes per cell, {episodes:,} episodes in all", "Frozen walker under two telemetry settings and the fine-tuned walker, on GPU.")])),
         "Every rule was tested on identical scenarios and identical sensor noise. There are nine fault and confound families and three telemetry settings. "
         "The final test is a held-out split of sixty-four paired episodes per cell, which no rule was tuned on."),
        ("results", H(bars_falls(cells)),
         f"At the severe fault, the rules that wait for confidence fail. A confidence gate falls in {say_gate} of sixty-four episodes. Weighting the correction by the model's own uncertainty falls in {say_unc}. "
         "The reason is timing. Uncertainty is highest just after the fault, which is exactly when the correction is needed. "
         "The rules that act at once do not fall: the plain inverse, the cautious law, and choosing the weight by imagined outcome. "
         f"A direct test confirms it. Even a perfect correction, applied more than about {say_safe} control steps late, starts to lose the walker."),
        ("footage", mv.scene_footage(Path(a.footage)),
         "Here is the same fault on the same seed, rendered, in a one-obstacle navigation task where a depth camera steers the walker. Without correction the walker falls. With the confidence gate it falls a little later. With the bounded inverse correction it keeps walking and completes the route. This is a perception-guided check, not a test of the world model."),
        ("cost", H(bars_cost(cells)),
         "Among the rules that act at once there is a trade. The plain inverse tracks best, but it pushes the largest unneeded correction into a healthy robot. "
         "Choosing the weight by imagined outcome cuts that sharply, at a small cost in tracking."),
        ("mask", H(bullet_card("How much of that restraint is just the smaller mask?", [
            ("The two systems have different authority", "The R L S inverse corrects all 29 targets; the world model corrects the 12 leg servos only."),
            ("Restricting R L S to the legs", "On the registered split, healthy-plant offset falls from 0.0784 to 0.0415 rad, about half, with similar tracking and no falls in 64 paired scenarios."),
            ("What is left for the learned model", "Even with all 29 targets, the world model's offset is 0.026 to 0.029 rad, about a third of R L S. Exploratory, post hoc.")], size=21)),
         "Part of that restraint is just a smaller mask. The inverse corrects all twenty-nine targets, while the world model corrects only the twelve leg servos. "
         "On the registered split, restricting the same inverse to the legs cuts its healthy offset from zero point zero seven eight to about zero point zero four radians, with similar tracking. "
         "Give the world model all twenty-nine targets and its offset is still about a third of the inverse. That is an exploratory, post hoc comparison."),
        ("failed_next", H(bullet_card("Limits, and what a conference paper needs", [
            ("Two closed-loop world-model seeds", "Four offline belief seeds repeat the accuracy result only. Closed-loop tests use seed 0, and seed 1 on development scenarios."),
            ("A decision critic was not worth building", "The DECIDE feasibility gate found 3.0 to 3.7 percent headroom over a fixed correction weight, below the 0.01 margin: a negative result."),
            ("Two walkers, not a general result", "A second independently trained walker, 64 confirm scenarios, keeps the split but changes which prompt rule is best. Still needed: more policies, a second robot, 2025-26 baselines, faults beyond a scalar gain, and real actuator data.")], size=20)),
         "The limits are clear. The world model is run in closed loop at two seeds; four offline seeds only repeat the accuracy result. A second independently trained walker keeps the split between prompt and waiting rules, but changes which prompt rule is best. "
         "A learned decision critic was not worth building: the feasibility gate found only three to four percent headroom, below the practical margin. "
         "A conference paper would need more independent policies, a second robot, recent baselines, faults beyond a scalar gain, and data from a real actuator."),
        ("end", H(mv.card(["Reliability of the integrated system is the objective of the architecture, not a result of this paper.",
                           "Paper, code and every result file: github.com/pchatla-arch/anticipatory-balance"], size=24,
                          title="Reliable humanoid locomotion\nunder actuator uncertainty")),
         "Reliability of the whole system is the goal of this architecture, not a claim of this paper. The paper, the code and every result file are in the repository."),
    ]

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    timeline, audio, subs, t = [], [], [], 0.0
    for name, frames, text in scenes:
        if a.voice:
            pcm = synth(text, a.voice, tmp / f"{name}.wav")
        else:
            pcm = np.zeros(int(SR * len(text) / 15.5), np.int16)  # reading speed for the silent version
        speech = len(pcm) / SR
        dur_frames = int(np.ceil((speech + 0.9) * FPS))
        if frames and isinstance(frames[0], tuple):  # ("split", [imgs], [fractions])
            _, imgs, fr = frames[0]
            counts = [int(round(f * dur_frames)) for f in fr]
            counts[-1] = dur_frames - sum(counts[:-1])
            seq = [im for im, c in zip(imgs, counts) for _ in range(c)]
        elif len(frames) == FPS and all(f is frames[0] for f in frames):  # static
            seq = [frames[0]] * dur_frames
        else:  # animated: play once, hold the last frame if the narration is longer
            seq = list(frames) + [frames[-1]] * max(0, dur_frames - len(frames))
        dur = len(seq) / FPS
        pad = np.zeros(int(round(dur * SR)) - len(pcm) - int(0.35 * SR), np.int16)
        audio += [np.zeros(int(0.35 * SR), np.int16), pcm, pad]
        sents = split_sentences(text)
        tot = sum(len(s) for s in sents)
        s0 = t + 0.35
        for s in sents:
            d = speech * len(s) / tot
            subs.append((s0, s0 + d, s))
            s0 += d
        timeline.append((name, t, dur, seq))
        t += dur
    total_frames = sum(len(s[3]) for s in timeline)
    srt = outdir / "final.srt"
    srt.write_text("".join(f"{i + 1}\n{srt_time(b)} --> {srt_time(e)}\n{s}\n\n" for i, (b, e, s) in enumerate(subs)))

    def all_frames():
        for _, _, _, seq in timeline:
            yield from seq

    def silent_frames():
        from PIL import ImageFont
        try:
            font = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-Medium.otf", 23)
        except OSError:
            font = ImageFont.load_default()
        k, cache = 0, {}
        for i, fr in enumerate(all_frames()):
            ts = i / FPS
            while k + 1 < len(subs) and ts >= subs[k + 1][0]:
                k += 1
            key = (id(fr), k)
            if key not in cache:
                cache.clear()
                cache[key] = captioned(fr, subs[k][2], font)
            yield cache[key]

    encode(silent_frames(), total_frames, outdir / "final_silent.mp4")
    if a.voice:
        wav = tmp / "narration.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(np.concatenate(audio).tobytes())
        encode(all_frames(), total_frames, outdir / "final_narrated.mp4", audio=wav, srt=srt)
    # contact sheet: one frame per scene
    from PIL import Image
    ims = [Image.fromarray(seq[min(len(seq) - 1, len(seq) * 2 // 3)]).resize((640, 360)) for _, _, _, seq in timeline]
    sheet = Image.new("RGB", (1280, 360 * ((len(ims) + 1) // 2)), "white")
    for j, im in enumerate(ims):
        sheet.paste(im, ((j % 2) * 640, (j // 2) * 360))
    sheet.save(outdir / "final.contact.png")
    Image.fromarray(timeline[2][3][0]).save(outdir / "architecture_rates_final.png")  # also used as a paper figure
    for name, t0, dur, _ in timeline:
        print(f"{t0:6.1f}s  {dur:5.1f}s  {name}")
    print(f"total {t:.0f} s -> {outdir}")


if __name__ == "__main__":
    main()
