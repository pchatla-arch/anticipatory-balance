#!/usr/bin/env python3
"""Draw the implemented G3 architecture as native vector artwork.

Reproduction requires matplotlib, the Git source repository, and the archived
execution manifest. No simulation or generative-image model is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.path import Path as MplPath


SOURCE = "3e76c94525952cd1c6ed0b3b455759a06809bc2e"
CODE = {
    "scripts/eval_g3_depth_actuator.py": [
        "depth_renderer.enable_depth_rendering()", "if t % args.capture_every == 0:",
        "headpos = np.asarray(cpu_data.cam_xpos[camera_id]).copy()",
        "cmd = jp.array([vx, 0.0, wz], dtype=jp.float32)",
        "adapter.assimilate_captured(state.info, t)",
        'info0["adaptive_oracle"] = jp.array(False)',
    ],
    "foresight/adaptive/obstacle_depth.py": [
        "class ObstacleNavigator:", "def _memory_route_clear(", "def detect_from_depth(",
        "Assumes flat ground z=0", "radius_m=0.30",
    ],
    "foresight/adaptive/obstacle_route.py": ["def plan_route(", "class WaypointFollower:"],
    "foresight/adaptive/single_causal_controller.py": [
        "class SingleCausalAdapter:", "self._choose(", "S.queue_release(",
        '"decision_usable_from_tick": int(step) + 1',
    ],
    "foresight/adaptive/estimation.py": [
        "def rls_update(", "def heuristic_gate(", "def estimated_inverse(", "def causal_position(",
    ],
    "foresight/adaptive/sensing.py": [
        "DECLARED = TelemetryConfig(", "latency_min=1, latency_max=3, dropout=0.02",
        "def queue_release(",
    ],
    "foresight/adaptive/actuator_env.py": [
        "def bounded_offset(", "max_correction_rad=0.20", "max_correction_rate_rad_s=2.0",
        "before_control_clip = reference + delta", "has_correction = enabled & jp.any(delta != 0)",
    ],
    "foresight/eval/rollout.py": ["def load_policy(", "make_inference_fn(params, deterministic=deterministic)"],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evidence(repo, manifest_path):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    assert manifest["source_commit"] == SOURCE
    assert manifest["common"]["dt"] == .02
    assert manifest["common"]["capture_every"] == 5
    assert manifest["common"]["depth_res"] == 96
    refs = {}
    for filename, anchors in CODE.items():
        raw = subprocess.check_output(["git", "-C", str(repo), "show", f"{SOURCE}:{filename}"])
        content = raw.decode()
        missing = [anchor for anchor in anchors if anchor not in content]
        assert not missing, (filename, missing)
        refs[filename] = {"sha256": sha(raw),
            "git_blob_sha1": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
            "checked_code_anchors": anchors,
            "source_url": f"https://github.com/pchatla-arch/anticipatory-balance/blob/{SOURCE}/{filename}"}
    return {"source_commit": SOURCE, "execution_manifest_sha256": sha(manifest_bytes),
            "execution_manifest_path": str(manifest_path), "source_files": refs,
            "control_hz": 50, "depth_hz": 10, "depth_pixels": [96, 96],
            "nominal_checkpoint_tree_sha256": manifest["checkpoint_tree_sha256"],
            "frozen_heuristic_sha256": manifest["heuristic_sha256"]}


def draw_architecture(out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": SOURCE})
    fig = plt.figure(figsize=(9.6, 7.45), facecolor="white")
    ax = fig.add_axes([0.025, 0.02, 0.95, 0.96])
    ax.set_xlim(-.1, 18.5)
    ax.set_ylim(-1.75, 12.05)
    ax.axis("off")
    colors = {"ink": "#24384B", "muted": "#52677B", "blue": "#16749A",
              "orange": "#AD6813", "red": "#A73E3E", "border": "#8B9BAB"}
    palette = {"sense": ("#EBF5FA", "#4B8DA8"), "control": ("#F2F4F8", "#798A9B"),
               "adapt": ("#FFF5E6", "#C8994C"), "plant": ("#EAF5ED", "#60916B"),
               "eval": ("#FBEFEE", "#B66C68")}
    nodes, edges, fitted_text = {}, [], []

    def text(x, y, value, size=8, color="ink", ha="center", weight="normal", va="center", **kwargs):
        return ax.text(x, y, value, fontsize=size, color=colors.get(color, color),
                       ha=ha, va=va, fontweight=weight, zorder=5, **kwargs)

    def node(key, x, y, w, h, title, lines, role="control"):
        face, edge = palette[role]
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.035,rounding_size=0.08",
                             facecolor=face, edgecolor=edge, linewidth=.9,
                             linestyle=(0, (4, 2)) if role == "eval" else "solid", zorder=3)
        ax.add_patch(box)
        fitted_text.append((text(x + w/2, y + h - .27, title, 8.5, weight="bold"), w - .20))
        top = y + h - .65
        for index, line in enumerate(lines):
            fitted_text.append((text(x + w/2, top - .31*index, line, 7.7), w - .20))
        nodes[key] = {"xywh": [x, y, w, h], "title": title, "lines": lines, "role": role}

    def arrow(start, end, via=(), color="ink", dashed=False, label=None, label_xy=None,
              label_size=7.5, align="center"):
        points = [start, *via, end]
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points)-1))
        patch = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=9,
                                linewidth=.95, color=colors[color],
                                linestyle=(0, (4, 2)) if dashed else "solid", zorder=2)
        ax.add_patch(patch)
        if label:
            text(*label_xy, label, label_size, color, ha=align,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        edges.append({"points": points, "role": color, "dashed": dashed, "label": label})

    text(.4, 11.63, "Implemented perception-guided navigation and adaptive execution", 13,
         ha="left", weight="bold")
    text(.4, 11.18, "Frozen G1 locomotion controller  |  Simulation development system  |  Source 3e76c945", 8.8,
         "muted", ha="left")

    # Perception/navigation row. Robot and camera poses are deliberately explicit.
    node("depth", .4, 8.45, 3.0, 1.48, "Head depth • 10 Hz", ["Rendered by MuJoCo", "96 × 96 metric depth"], "sense")
    node("detector", 4.05, 8.45, 3.25, 1.48, "Geometric detection", ["Confirmed static memory", "Flat floor; radius prior 0.30 m"], "sense")
    node("nav", 7.95, 8.45, 3.45, 1.48, "Navigator • 50 Hz", ["Goal + geometric detour", "Waypoints + stop rules"], "sense")
    node("pose", 12.45, 8.45, 4.15, 1.48, "Disclosed simulator inputs", ["Robot world (x, y, yaw)", "Camera extrinsics + calibration"], "sense")
    arrow((3.4, 9.19), (4.05, 9.19))
    arrow((7.3, 9.19), (7.95, 9.19))
    arrow((12.45, 9.5), (5.67, 9.93), via=[(12.04, 9.5), (12.04, 10.28), (5.67, 10.28)], color="blue",
          label="Camera geometry + robot pose", label_xy=(8.8, 10.29), label_size=7.2)
    arrow((12.45, 8.86), (11.4, 8.86), color="blue", label="Robot pose", label_xy=(11.94, 9.03), label_size=6.8)

    # Main target/plant path, with a distinct sum and final range projection.
    node("ppo", .4, 4.9, 3.0, 1.48, "Frozen PPO • 50 Hz", ["Command + proprioception", "Fixed nominal checkpoint"])
    node("nominal", 4.05, 4.9, 3.25, 1.48, "Nominal joint targets", [r"$q_{\rm nom}=q_0+s\,a$", "Range-clipped reference r"])
    node("clip", 9.2, 4.9, 2.75, 1.48, "Target clipping", [r"$u=\mathrm{clip}(r+\delta)$", "Actuator ctrlrange"])
    node("plant", 13.0, 4.9, 3.6, 1.48, "G1 MuJoCo / MJX", ["Position actuators", "20 ms control steps"], "plant")
    ax.add_patch(Circle((8.22, 5.64), .26, facecolor="white", edgecolor=colors["ink"], linewidth=1, zorder=3))
    text(8.22, 5.64, "+", 13, weight="bold")
    arrow((3.4, 5.64), (4.05, 5.64), label="a", label_xy=(3.72, 5.87))
    arrow((7.3, 5.64), (7.96, 5.64), label="r", label_xy=(7.63, 5.87))
    arrow((8.48, 5.64), (9.2, 5.64))
    arrow((11.95, 5.64), (13., 5.64), label="Target", label_xy=(12.47, 5.91), label_size=7.1)
    arrow((9.67, 8.45), (1.9, 6.38), via=[(9.67, 7.38), (1.9, 7.38)],
          label=r"Body command $(v_x,\;0,\;\omega_z)$", label_xy=(5.6, 7.39), label_size=8.1)

    # Causal adaptation path. The limiting operation precedes control clipping.
    node("rls", .4, 2.25, 3.0, 1.48, "Causal RLS observer", ["Source-ordered delivery", "Post-physics update"], "adapt")
    node("rule", 4.05, 2.25, 3.25, 1.48, "Correction • 50 Hz", ["None / frozen gate / inverse", r"Uses $\hat g$, $\hat q$, and reference r"], "adapt")
    node("limits", 7.95, 2.25, 3.5, 1.48, "Offset limits", [r"$|\delta|\leq 0.20\ \mathrm{rad}$", r"$|\Delta\delta|\leq 2.0\ \mathrm{rad/s}\times 0.02\ \mathrm{s}$"], "adapt")
    node("telemetry", 13.0, 2.25, 3.6, 1.48, "Declared telemetry", ["q, velocity, held target, effort", "Noise + delay + dropout"], "adapt")
    arrow((3.4, 2.99), (4.05, 2.99), color="orange", label="State", label_xy=(3.72, 3.24), label_size=7.1)
    arrow((7.3, 2.99), (7.95, 2.99), color="orange", label=r"$\delta_{\rm req}$", label_xy=(7.62, 3.24))
    arrow((5.67, 4.9), (5.67, 3.73), label="Reference r", label_xy=(5.67, 4.3), label_size=7.3)
    arrow((9.7, 3.73), (8.22, 5.38), via=[(9.7, 4.3), (8.22, 4.3)], color="orange",
          label=r"Bounded $\delta$", label_xy=(9.05, 4.31), label_size=7.3)
    arrow((14.8, 4.9), (14.8, 3.73), color="orange", label="Post-step capture", label_xy=(14.8, 4.3), label_size=7.3)
    arrow((14.8, 2.25), (1.9, 2.25), via=[(14.8, 1.64), (1.9, 1.64)], color="orange",
          label="Released packets only; a post-step update is first usable at the next decision", label_xy=(8.0, 1.65), label_size=7.1)

    # Simulator observation edges are separate from the evaluator's hidden labels.
    arrow((14.1, 6.38), (14.1, 8.45), color="blue",
          label="Robot / camera state", label_xy=(14.1, 7.4), label_size=7.2)
    arrow((16.6, 6.0), (1.9, 9.93), via=[(18.06, 6.0), (18.06, 10.72), (1.9, 10.72)], color="blue",
          label="Scene + articulated state for rendering", label_xy=(13.95, 10.74), label_size=7.1)
    arrow((16.6, 5.3), (.4, 5.3), via=[(18.06, 5.3), (18.06, -.43), (.08, -.43), (.08, 5.3)], color="blue",
          label="Returned policy observation (proprioception), 50 Hz", label_xy=(6.1, -.42), label_size=7.7)

    node("evaluation", 10.75, .05, 5.85, 1.24, "Evaluator / plant injection only",
         ["True leg gain + onset / return; obstacle world pose", "Physics injection and outcome audit only"], "eval")
    arrow((16.6, .67), (16.6, 5.66), via=[(17.3, .67), (17.3, 5.66)], color="red", dashed=True)
    text(.4, .61, "No hidden-truth edge to the practical controller.", 7.7, "red", ha="left", weight="bold")
    text(.4, .23, "Simulator pose / camera inputs are explicitly disclosed above.", 7.3, "muted", ha="left")

    # Compact publication notes: preserve the implementation's important caveats.
    text(.4, -.96, "Frozen checkpoint and gate; no policy training in this evaluation. All arms run the same shadow observer.",
         7.4, "muted", ha="left")
    text(.4, -1.28, "Range clipping can change effective offsets faster than the request slew bound. Original-action bypass requires an all-zero bounded correction vector.",
         6.9, "muted", ha="left")
    text(.4, -1.57, "Single static obstacle, flat-floor geometry, known approximate radius; simulator sensing and pose assumptions are part of this prototype.",
         6.9, "muted", ha="left")

    # Fit actual font metrics within each node; preserve vector text in exports.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item, available_units in fitted_text:
        allowed = ax.transData.transform((available_units, 0))[0] - ax.transData.transform((0, 0))[0]
        width = item.get_window_extent(renderer=renderer).width
        if width > allowed:
            item.set_fontsize(item.get_fontsize() * allowed / width)
    fig.canvas.draw()
    for item, available_units in fitted_text:
        allowed = ax.transData.transform((available_units, 0))[0] - ax.transData.transform((0, 0))[0]
        assert item.get_window_extent(renderer=fig.canvas.get_renderer()).width <= allowed + .5
        assert item.get_fontsize() >= 6.7, (item.get_text(), item.get_fontsize())
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("pdf", "svg", "png"):
        path = out / f"g3_implemented_architecture.{suffix}"
        kwargs = {"dpi": 300} if suffix == "png" else {}
        metadata = None
        if suffix == "pdf":
            metadata = {"Title": "Implemented G3 simulation architecture", "Creator": "Matplotlib code-native vector drawing",
                        "CreationDate": None, "ModDate": None}
        elif suffix == "svg":
            metadata = {"Title": "Implemented G3 simulation architecture", "Creator": "Matplotlib code-native vector drawing",
                        "Date": None}
        fig.savefig(path, facecolor="white", metadata=metadata, **kwargs)
        outputs.append({"filename": path.name, "bytes": path.stat().st_size, "sha256": sha(path.read_bytes())})
    plt.close(fig)
    return {"canvas_inches": [9.6, 7.45], "nodes": nodes, "edges": edges, "outputs": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    provenance = evidence(args.repo.resolve(), args.manifest.resolve())
    drawing = draw_architecture(args.out.resolve())
    result = {"kind": "CODE_NATIVE_IMPLEMENTED_ARCHITECTURE", "generated_imagery": False,
              "claim": "Description of the implemented frozen simulation stack; no new algorithm or training claim.",
              "source_evidence": provenance, "drawing": drawing,
              "script_sha256": sha(Path(__file__).read_bytes()),
              "matplotlib_version": matplotlib.__version__}
    (args.out / "g3_architecture_provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"source_commit": SOURCE, "outputs": drawing["outputs"]}, indent=2))


if __name__ == "__main__":
    main()
