#!/usr/bin/env python3
"""Results video for the AA228 final paper: seed 44 of the G3-B2 navigation batch, three correction arms
side by side under the gain-0.55 leg fault, with synchronized plots drawn from the per-tick control traces,
a context sequence (healthy plant and gain 0.70), a results card and an end card.

Inputs (all committed artefacts, no physics):
  --videos  directory with s44_<cell>.mp4 (320x240, 10 fps; from results/g3_b2_20261129T195331Z_2da9b7 on
            the foresight/experiment-results branch, revision 22a0746)
  --traces  directory with s44_<cell>/control_trace.jsonl from the same run
  --audit   docs/adaptive_execution/reviews/g3_b2/claude_audit_20261129T195331Z_2da9b7.json (results card)

  python scripts/make_results_video.py --videos <dir> --traces <dir> --out paper/video/aa228_results_seed44.mp4

Frames are composed at 1920x1080 at the source's 10 fps (one frame per five control ticks) and encoded with
ffmpeg at 30 fps (H.264, yuv420p).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
INK = (31, 42, 55)
QUIET = (91, 100, 114)
RED = (176, 74, 74)
GREEN = (59, 138, 79)
COL = {"none": (107, 114, 128), "gate": (42, 111, 151), "inverse": (224, 123, 42)}
FAULT_FILL = (251, 234, 234)
FONT_DIR = Path("/usr/share/fonts/opentype/inter")
LEG_MASK_PATH = Path("results/bench_dev_cpu_v1_frozen/declared/actuators.json")


def font(size, weight="Regular"):
    for cand in (FONT_DIR / f"Inter-{weight}.otf", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if cand.exists():
            return ImageFont.truetype(str(cand), size)
    return ImageFont.load_default()


F = {k: font(s, w) for k, (s, w) in {
    "title": (64, "Bold"), "h1": (44, "SemiBold"), "h2": (32, "SemiBold"), "body": (28, "Regular"),
    "small": (22, "Regular"), "label": (26, "SemiBold"), "badge": (24, "Bold"), "mono": (24, "Medium"),
}.items()}


# ----------------------------------------------------------------------------- data
def load_trace(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def extract_frames(mp4: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), str(out_dir / "f_%05d.png")], check=True)
    return sorted(out_dir.glob("f_*.png"))


class Arm:
    def __init__(self, key, label, desc, mp4, trace_dir, frames_dir, leg):
        self.key, self.label, self.desc = key, label, desc
        self.frames = [Image.open(p).convert("RGB") for p in extract_frames(mp4, frames_dir)]
        self.rows = load_trace(trace_dir / "control_trace.jsonl")
        status = json.loads((trace_dir / "run_status.json").read_text())
        self.goal = bool(status.get("goal_reached"))
        self.fell = any(bool(r.get("fell")) for r in self.rows) or bool(status.get("fell"))
        self.last_tick = int(self.rows[-1]["tick"])
        self.fall_tick = next((int(r["tick"]) for r in self.rows if r.get("fell")), None)
        t = np.array([r["tick"] for r in self.rows], dtype=float)
        self.time = t / 50.0
        self.err = np.array([float(r["velocity_body_post_mps"][0]) - float(r["command"][0]) for r in self.rows])
        self.ghat = np.array([np.mean([float(x) for x, m in zip(r["gain_estimate_post"], leg) if m]) for r in self.rows])
        self.off = np.array([max(abs(float(x)) for x, m in zip(r["effective_offset_rad"], leg) if m) for r in self.rows])
        self.open_share = np.array([np.mean([int(x) == 0 for x, m in zip(r["gate_reason_pre"], leg) if m]) if r.get("gate_reason_pre") else 0.0 for r in self.rows])

    def frame_at(self, k):
        return self.frames[min(k, len(self.frames) - 1)]

    def row_at(self, tick):
        i = min(tick, len(self.rows) - 1)
        return self.rows[i]


# ----------------------------------------------------------------------------- drawing helpers
def text(d, xy, s, f, fill=INK, anchor="la"):
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def centered(d, y, s, f, fill=INK, x=W // 2):
    d.text((x, y), s, font=f, fill=fill, anchor="ma")


def panel(canvas, img, box, border):
    x, y, w, h = box
    im = img.resize((w, h), Image.LANCZOS)
    canvas.paste(im, (x, y))
    ImageDraw.Draw(canvas).rectangle([x, y, x + w - 1, y + h - 1], outline=border, width=4)


def banner(d, box, s, fill):
    x, y, w, h = box
    d.rectangle([x, y + h - 64, x + w - 1, y + h - 1], fill=fill)
    d.text((x + w // 2, y + h - 32), s, font=F["badge"], fill=(255, 255, 255), anchor="mm")


def wrap_lines(d, s, f, max_w):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if d.textlength(trial, font=f) <= max_w:
            cur = trial
        else:
            lines.append(cur); cur = w_
    if cur:
        lines.append(cur)
    return lines


def paragraph(d, xy, s, f, max_w, fill=INK, gap=10):
    x, y = xy
    for ln in wrap_lines(d, s, f, max_w):
        d.text((x, y), ln, font=f, fill=fill)
        y += f.size + gap
    return y


# ----------------------------------------------------------------------------- plots (matplotlib, reused figure)
class Plots:
    def __init__(self, arms, t_max, fault=(4.0, 18.0), width_px=1880, height_px=390):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13,
                             "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
        self.fig, self.axes = plt.subplots(1, 3, figsize=(width_px / 100, height_px / 100), dpi=100)
        self.fig.subplots_adjust(left=0.045, right=0.995, top=0.88, bottom=0.19, wspace=0.22)
        self.arms = arms
        self.lines = {}
        titles = ["Forward speed error, achieved − commanded (m/s)", "Leg-mean gain estimate ĝ", "Max applied leg offset |δ| (rad)"]
        for ax, title in zip(self.axes, titles):
            ax.set_xlim(0, t_max); ax.set_title(title, loc="left"); ax.set_xlabel("time (s)")
            ax.axvspan(fault[0], fault[1], color="#fbeaea", zorder=0)
            ax.grid(alpha=0.25)
        self.axes[0].set_ylim(-0.6, 0.9); self.axes[0].axhline(0, color="k", lw=1)
        self.axes[1].set_ylim(0.4, 1.15)
        self.axes[1].step([0, fault[0], fault[1], t_max], [1.0, 0.55, 1.0, 1.0], where="post", color="k", ls="--", lw=1.5, label="true gain")
        self.axes[2].set_ylim(0, 0.24); self.axes[2].axhline(0.20, color="k", ls=":", lw=1.5, label="0.20 rad bound")
        for arm in arms:
            c = tuple(v / 255 for v in COL[arm.key])
            self.lines[(arm.key, 0)], = self.axes[0].plot([], [], color=c, lw=2.2, label=arm.label)
            self.lines[(arm.key, 1)], = self.axes[1].plot([], [], color=c, lw=2.2, label=arm.label)
            self.lines[(arm.key, 2)], = self.axes[2].plot([], [], color=c, lw=2.2, label=arm.label)
        self.cursors = [ax.axvline(0, color="#1f2a37", lw=1.2) for ax in self.axes]
        for ax in self.axes[1:]:
            handles, labels = ax.get_legend_handles_labels()
            keep = [(h, l) for h, l in zip(handles, labels) if l in ("true gain", "0.20 rad bound")]
            ax.legend([h for h, _ in keep], [l for _, l in keep], loc="lower right")

    def render(self, tick):
        t_now = tick / 50.0
        for arm in self.arms:
            n = min(tick + 1, len(arm.rows))
            self.lines[(arm.key, 0)].set_data(arm.time[:n], arm.err[:n])
            self.lines[(arm.key, 1)].set_data(arm.time[:n], arm.ghat[:n])
            self.lines[(arm.key, 2)].set_data(arm.time[:n], arm.off[:n])
        for c in self.cursors:
            c.set_xdata([t_now, t_now])
        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
        return Image.fromarray(buf.copy())


# ----------------------------------------------------------------------------- scenes
def scene_title(n_frames):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    centered(d, 300, "Reliable Humanoid Navigation Under Actuator Uncertainty", F["title"])
    centered(d, 385, "Perception-Guided Planning and Adaptive Execution", F["h1"], QUIET)
    centered(d, 520, "Results video — frozen Unitree G1 walker, MuJoCo simulation", F["h2"])
    centered(d, 600, "Prasuna Chatla · AA228/CS238 Decision Making under Uncertainty · Stanford University · Autumn 2026", F["body"], QUIET)
    centered(d, 720, "github.com/pchatla-arch/anticipatory-balance", F["mono"], QUIET)
    return [im] * n_frames


def scene_setup(n_frames, sample: Image.Image):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    text(d, (80, 70), "The task and the fault", F["h1"])
    lines = [
        "A frozen PPO walking policy drives the G1 toward a goal 5 m ahead; a cylinder (radius 0.30 m) stands at x = 2.8 m.",
        "The navigator sees only 96 × 96 head-camera depth at 10 Hz and detours around the cylinder; the policy and the navigator never change.",
        "At tick 200 (t = 4.0 s) the 12 leg servos lose 45 % of their gain (gain 0.55); at tick 900 (t = 18.0 s) the gain is restored. Nothing tells the policy.",
        "An execution layer estimates the gain online from delayed, noisy, dropped telemetry (recursive least squares) and may add a bounded offset to the policy's joint targets: at most 0.20 rad, at most 2 rad/s.",
        "Three ways to use the belief are compared on the same seed: no correction · a confidence gate that acts only when five tests pass · the ungated inverse on the point estimate.",
    ]
    y = 150
    for ln in lines:
        d.ellipse([84, y + 12, 96, y + 24], fill=INK)
        y = paragraph(d, (116, y), ln, F["body"], 1000) + 14
    sx, sy, sw, sh = 1220, 150, 620, 465
    panel(im, sample, (sx, sy, sw, sh), QUIET)
    d = ImageDraw.Draw(im)
    paragraph(d, (sx, sy + sh + 14), "Fixed external camera at t = 0: the walker starts at the left, the cylinder stands ahead, the goal lies beyond the right edge of the frame.", F["small"], sw, QUIET)
    # annotations (approximate positions in the 320x240 frame scaled to the panel)
    for (fx, fy, label, dx, dy) in ((58, 124, "walker (start)", 30, 118), (176, 106, "cylinder, x = 2.8 m", 60, -60)):
        px, py = sx + fx * sw / 320, sy + fy * sh / 240
        d.line([px + dx, py + dy, px, py], fill=INK, width=3)
        d.text((px + dx, py + dy + (8 if dy > 0 else -36)), label, font=F["label"], fill=INK, anchor="ma")
    text(d, (80, H - 120), "Every number shown comes from the per-tick control traces of the run (results revision 22a0746); the oracle fed the true gain is the ceiling and is not shown here.", F["small"], QUIET)
    return [im] * n_frames


def scene_main(arms, plots: Plots, n_frames, fault_ticks=(200, 900)):
    frames = []
    boxes = [(60, 128, 580, 435), (670, 128, 580, 435), (1280, 128, 580, 435)]
    for k in range(n_frames):
        tick = 5 * k
        im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
        text(d, (60, 22), "G3-B2 seed 44 · leg gain 0.55 at ticks 200–900 · declared telemetry", F["h2"])
        # timeline
        tx0, tx1, ty = 60, 1860, 92
        d.line([tx0, ty, tx1, ty], fill=(209, 213, 219), width=6)
        fx0 = tx0 + (tx1 - tx0) * fault_ticks[0] / 1350; fx1 = tx0 + (tx1 - tx0) * fault_ticks[1] / 1350
        d.line([fx0, ty, fx1, ty], fill=RED, width=6)
        cx = tx0 + (tx1 - tx0) * min(tick, 1350) / 1350
        d.ellipse([cx - 9, ty - 9, cx + 9, ty + 9], fill=INK)
        state = "healthy plant" if tick < fault_ticks[0] else ("FAULT ACTIVE — leg gain 0.55" if tick < fault_ticks[1] else "gain restored to 1.0")
        state_col = RED if fault_ticks[0] <= tick < fault_ticks[1] else (GREEN if tick >= fault_ticks[1] else QUIET)
        text(d, (1860, 28), f"t = {tick / 50:5.1f} s · tick {tick:4d} · {state}", F["label"], state_col, anchor="ra")
        for arm, box in zip(arms, boxes):
            panel(im, arm.frame_at(k), box, COL[arm.key])
            d = ImageDraw.Draw(im)
            x, y, w, h = box
            text(d, (x, y - 34), arm.label, F["label"], COL[arm.key])
            r = arm.row_at(tick)
            gh = float(np.mean([float(v) for v, m in zip(r["gain_estimate_post"], plots.leg) if m]))
            off = max(abs(float(v)) for v, m in zip(r["effective_offset_rad"], plots.leg) if m)
            status = f"ĝ = {gh:.2f}   |δ|max = {off:.2f} rad"
            if arm.key == "gate":
                status += f"   gate open on {int(round(arm.open_share[min(tick, len(arm.rows) - 1)] * 12))}/12 legs"
            text(d, (x, y + h + 10), status, F["mono"], INK)
            text(d, (x, y + h + 44), arm.desc, F["small"], QUIET)
            if arm.fell and tick >= arm.fall_tick:
                banner(d, box, f"FELL at tick {arm.fall_tick}  (t = {arm.fall_tick / 50:.1f} s)", RED)
            elif arm.goal and tick >= arm.last_tick:
                banner(d, box, f"GOAL REACHED at tick {arm.last_tick}  (t = {arm.last_tick / 50:.1f} s)", GREEN)
        lx = 60
        for arm in arms:
            d.rectangle([lx, 660, lx + 36, 668], fill=COL[arm.key]); text(d, (lx + 48, 650), arm.label, F["small"], INK)
            lx += 48 + int(d.textlength(arm.label, font=F["small"])) + 40
        text(d, (lx + 20, 650), "fault window shaded · dashed: true gain / 0.20 rad bound · all three arms run the same observer", F["small"], QUIET)
        im.paste(plots.render(tick), (20, 680))
        frames.append(im)
    return frames


def scene_context(arms, n_frames, leg, step=2, fault_ticks=(200, 900)):
    """Four panels at 2x speed: healthy none/gate and gain-0.70 none/gate on the same seed, with the gain
    estimate of every arm and the applied offset of the two gate arms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = []
    boxes = [(60, 160, 430, 322), (530, 160, 430, 322), (1000, 160, 430, 322), (1470, 160, 430, 322)]
    cols = [(107, 114, 128), (42, 111, 151), (107, 114, 128), (224, 123, 42)]
    dashed = {"moderate_none"}                      # the two no-correction arms share a colour; one is dashed
    t_max = n_frames * step / 10.0
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(18.8, 4.4), dpi=100)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.9, bottom=0.17, wspace=0.16)
    for ax in axes:
        ax.set_xlim(0, t_max); ax.set_xlabel("time (s)"); ax.grid(alpha=0.25)
        ax.axvspan(fault_ticks[0] / 50, fault_ticks[1] / 50, color="#fbeaea", zorder=0)
    axes[0].set_ylim(0.55, 1.15)
    axes[0].set_title("Leg-mean gain estimate ĝ of every arm; dashed: true gain", loc="left")
    axes[0].step([0, fault_ticks[0] / 50, fault_ticks[1] / 50, t_max], [1.0, 0.70, 1.0, 1.0], where="post", color="k", ls="--", lw=1.5)
    axes[0].axhline(1.0, color="k", ls="--", lw=1.5)
    axes[1].set_ylim(0, 0.24)
    axes[1].set_title("Max applied leg offset |δ| of the gate arms (rad); dotted: 0.20 rad bound", loc="left")
    axes[1].axhline(0.20, color="k", ls=":", lw=1.5)
    g_lines, o_lines = {}, {}
    for arm, col in zip(arms, cols):
        c = tuple(v / 255 for v in col)
        g_lines[arm.key], = axes[0].plot([], [], color=c, lw=2.2, ls="--" if arm.key in dashed else "-")
        if "gate" in arm.key:
            o_lines[arm.key], = axes[1].plot([], [], color=c, lw=2.2)
    cursors = [ax.axvline(0, color="#1f2a37", lw=1.2) for ax in axes]
    status_fonts = [F["mono"], font(21, "Medium"), font(19, "Medium")]
    for j in range(n_frames):
        k = j * step; tick = 5 * k
        im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
        text(d, (60, 18), "Same seed, healthy plant and gain 0.70 (played at 2× speed): every arm reaches the goal", F["h2"])
        paragraph(d, (60, 62), "Walking bench: at gain 0.70 the gate matches the oracle (0.0322 vs 0.0283) and withdraws once the gain is restored; "
                  "on a healthy plant it applies 0.0004 rad where the ungated inverse applies 0.076 rad.", F["small"], 1300, QUIET, gap=2)
        text(d, (1860, 24), f"t = {tick / 50:5.1f} s · tick {tick:4d}", F["label"], QUIET, anchor="ra")
        for arm, box, col in zip(arms, boxes, cols):
            panel(im, arm.frame_at(k), box, col)
            d = ImageDraw.Draw(im)
            x, y, w, h = box
            text(d, (x, y - 34), arm.label, F["label"], col)
            r = arm.row_at(tick)
            gh = float(np.mean([float(v) for v, m in zip(r["gain_estimate_post"], leg) if m]))
            off = max(abs(float(v)) for v, m in zip(r["effective_offset_rad"], leg) if m)
            status = f"ĝ = {gh:.2f}   |δ|max = {off:.2f} rad"
            if "gate" in arm.key:
                status += f"   open {int(round(arm.open_share[min(tick, len(arm.rows) - 1)] * 12))}/12"
            sf = next((f_ for f_ in status_fonts if d.textlength(status, font=f_) <= w), status_fonts[-1])
            text(d, (x, y + h + 10), status, sf, INK)
            if arm.goal and tick >= arm.last_tick:
                banner(d, box, f"GOAL at tick {arm.last_tick}  (t = {arm.last_tick / 50:.1f} s)", GREEN)
        # shared legend strip (matplotlib legends would sit on the traces)
        lx, ly = 60, 536
        for arm, col in zip(arms, cols):
            if arm.key in dashed:
                d.line([lx, ly + 4, lx + 14, ly + 4], fill=col, width=5); d.line([lx + 22, ly + 4, lx + 36, ly + 4], fill=col, width=5)
            else:
                d.rectangle([lx, ly, lx + 36, ly + 8], fill=col)
            text(d, (lx + 48, ly - 10), arm.label, F["small"], INK)
            lx += 48 + int(d.textlength(arm.label, font=F["small"])) + 40
        text(d, (lx + 20, ly - 10), "fault window shaded (gain-0.70 arms only)", F["small"], QUIET)
        for arm in arms:
            n = min(tick + 1, len(arm.rows))
            g_lines[arm.key].set_data(arm.time[:n], arm.ghat[:n])
            if arm.key in o_lines:
                o_lines[arm.key].set_data(arm.time[:n], arm.off[:n])
        for c in cursors:
            c.set_xdata([tick / 50, tick / 50])
        fig.canvas.draw()
        im.paste(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()), (20, 566))
        frames.append(im)
    plt.close(fig)
    return frames


def scene_results(n_frames, audit):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    text(d, (80, 60), "What the full evidence says", F["h1"])
    cells = ["healthy_none", "healthy_gate", "moderate_none", "moderate_gate", "severe_none", "severe_gate", "severe_inverse"]
    names = {"healthy_none": "healthy · none", "healthy_gate": "healthy · gate", "moderate_none": "gain 0.70 · none", "moderate_gate": "gain 0.70 · gate",
             "severe_none": "gain 0.55 · none", "severe_gate": "gain 0.55 · gate", "severe_inverse": "gain 0.55 · inverse"}
    s = audit["summary_by_cell"]
    x0, y = 80, 150
    text(d, (x0, y), "Navigation batch G3-B2 — 7 cells × 5 seeds, 1600 ticks", F["h2"]); y += 50
    hdr = ("cell", "reached goal", "fell", "fault-window tracking MSE")
    for i, hh in enumerate(hdr):
        text(d, (x0 + [0, 330, 520, 650][i], y), hh, F["label"], QUIET)
    y += 40
    for c in cells:
        v = s[c]
        mse = "—" if v["primary_mean"] is None else f"{v['primary_mean']:.4f}" + ("  (survivor only)" if v["primary_n"] == 1 else "")
        fell_col = RED if v["falls"] >= 4 else INK
        text(d, (x0, y), names[c], F["body"]); text(d, (x0 + 330, y), f"{v['completed']}/5", F["body"], GREEN if v["completed"] == 5 else INK)
        text(d, (x0 + 520, y), f"{v['falls']}/5", F["body"], fell_col); text(d, (x0 + 650, y), mse, F["body"])
        y += 42
    y += 20
    text(d, (x0, y), "Walking bench (CPU, 864 paired episodes + 384 held-out)", F["h2"]); y += 50
    for ln in ["gain 0.70: gate 0.0322 vs oracle 0.0283 vs inverse 0.0295 — within 0.004 of the oracle",
               "gain 0.55: uncorrected 8/8 fell · gate 6/8 (5/8 held out) · inverse 0/8 · oracle 0/8",
               "healthy plant: gate applies 0.0004 rad, inverse 0.076 rad — 10–200× more selective",
               "stale packets (5–10 ticks): the gate never opens; the inverse still recovers (0.0317 vs 0.0570)"]:
        d.ellipse([x0 + 4, y + 12, x0 + 16, y + 24], fill=INK); y = paragraph(d, (x0 + 36, y), ln, F["body"], 1060) + 4
    bx = 1240
    text(d, (bx, 170), "Finding", F["h2"])
    yy = paragraph(d, (bx, 225), "With a hard bound on the correction (0.20 rad, 2 rad/s), acting on the point estimate beats waiting for confidence.", F["body"], 590)
    yy = paragraph(d, (bx, yy + 16), "The gate's residual test rejects the estimator's own transient after a large gain step, and its age test closes the gate on a third of ticks at the declared latency; at the severe fault that delay is fatal.", F["body"], 590, QUIET)
    yy = paragraph(d, (bx, yy + 16), "Confidence should scale the correction, not switch it.", F["body"], 590)
    yy = paragraph(d, (bx, yy + 30), "Reliability of the navigation system is the objective of the architecture; five seeds on a selected start geometry do not establish it.", F["small"], 590, QUIET)
    d.rectangle([bx - 30, 150, 1860, yy + 30], outline=(209, 213, 219), width=3)
    return [im] * n_frames


def scene_end(n_frames):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    centered(d, 330, "Code, data, traces, videos and audits", F["h1"])
    centered(d, 410, "github.com/pchatla-arch/anticipatory-balance", F["h2"], QUIET)
    centered(d, 470, "navigation results on branch foresight/experiment-results (revision 22a0746) · CPU bench results on oaa/claude-bench", F["small"], QUIET)
    centered(d, 600, "Simulation only (MuJoCo 3.16 / MJX, MuJoCo Playground G1 joystick policy, frozen PPO checkpoint).", F["body"])
    centered(d, 650, "Fixed external camera; playback at real time except where marked 2×.", F["body"])
    centered(d, 760, "AI assistance (Claude Code and ChatGPT) was used for code, experiments, audits, figures and this video, as disclosed in the paper;", F["small"], QUIET)
    centered(d, 794, "the author made every design and gate decision.", F["small"], QUIET)
    return [im] * n_frames


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--audit", type=Path, default=Path("docs/adaptive_execution/reviews/g3_b2/claude_audit_20261129T195331Z_2da9b7.json"))
    ap.add_argument("--actuators", type=Path, default=LEG_MASK_PATH)
    ap.add_argument("--out", type=Path, default=Path("paper/video/aa228_results_seed44.mp4"))
    ap.add_argument("--fps-out", type=int, default=30)
    args = ap.parse_args(argv)
    leg = json.loads(args.actuators.read_text())["leg_mask"]
    audit = json.loads(args.audit.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        specs = {
            "none": ("No correction", "δ = 0; the policy as deployed"),
            "gate": ("Confidence gate (frozen)", "acts only when five tests pass"),
            "inverse": ("Bounded inverse", "acts on the point estimate every tick"),
        }
        severe = [Arm(k, *specs[k], args.videos / f"s44_severe_{k}.mp4", args.traces / f"s44_severe_{k}", td / f"severe_{k}", leg) for k in ("none", "gate", "inverse")]
        ctx_keys = [("healthy_none", "healthy · no correction"), ("healthy_gate", "healthy · confidence gate"), ("moderate_none", "gain 0.70 · no correction"), ("moderate_gate", "gain 0.70 · confidence gate")]
        context = [Arm(k, lab, "", args.videos / f"s44_{k}.mp4", args.traces / f"s44_{k}", td / k, leg) for k, lab in ctx_keys]
        n_main = max(len(a.frames) for a in severe) + 10          # hold the final state for a second
        plots = Plots(severe, t_max=n_main / 10.0)
        plots.leg = leg
        n_ctx = (max(len(a.frames) for a in context) + 10) // 2
        scenes = [scene_title(30), scene_setup(70, severe[2].frames[0]), scene_main(severe, plots, n_main),
                  scene_context(context, n_ctx, leg), scene_results(90, audit), scene_end(35)]
        frames_dir = td / "out"; frames_dir.mkdir()
        i = 0
        for sc in scenes:
            for im in sc:
                im.save(frames_dir / f"frame_{i:05d}.png"); i += 1
        print(f"{i} frames at 10 fps = {i / 10:.1f} s")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(frames_dir / "frame_%05d.png"),
                        "-r", str(args.fps_out), "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(args.out)], check=True)
        # a contact sheet of six representative frames for the paper's record
        picks = [35, 100 + 60, 100 + 120, 100 + 290, 100 + n_main + 40, 100 + n_main + n_ctx + 20]
        tiles = [Image.open(frames_dir / f"frame_{min(p, i - 1):05d}.png").resize((640, 360), Image.LANCZOS) for p in picks]
        sheet = Image.new("RGB", (1920, 720), "white")
        for j, t in enumerate(tiles):
            sheet.paste(t, ((j % 3) * 640, (j // 3) * 360))
        sheet.save(args.out.with_suffix(".contact.png"))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
