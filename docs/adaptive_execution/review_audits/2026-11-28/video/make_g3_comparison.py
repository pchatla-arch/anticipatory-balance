#!/usr/bin/env python3
"""Compose authentic archived G3 MP4s without running simulation or generating frames.

Usage: python make_g3_comparison.py --results-root /path/to/g3_pair --out /path/to/video
Requires ffmpeg and ffprobe. Source evidence is pinned to Git revision 55dfa2d2a15790f1caa13b9460faf268081225ab.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

RESULT_COMMIT = "55dfa2d2a15790f1caa13b9460faf268081225ab"
SOURCE_COMMIT = "7ea45d1522e3d70ee950b98eb4aee1fe35013fd5"
EXPECTED_BLOBS = {"none": "524ca47b9cc4fab8c5baf38c2739fd0ba4c5411f",
                  "heuristic_gate": "8d9cc2521360caa4f0a16d2e626efdd30972a11b"}


def hashes(path):
    b = path.read_bytes()
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()}


def probe(path):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))


def decoded_frame_digests(path, filters=None):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an"]
    if filters:
        cmd.extend(["-vf", filters])
    cmd.extend(["-fps_mode", "passthrough", "-f", "framemd5", "-"])
    result = subprocess.check_output(cmd, text=True)
    return [line.rsplit(",", 1)[-1].strip() for line in result.splitlines() if line and not line.startswith("#")]


def draw(text, x, y, size=22, color="white", enable=None, bold=False):
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
    if not Path(font).is_file():
        raise FileNotFoundError(font)
    # All draw strings below are fixed authored text; no shell interpolation.
    safe = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    f = f"drawtext=fontfile={font}:text='{safe}':x={x}:y={y}:fontsize={size}:fontcolor={color}"
    if enable:
        f += f":enable='{enable}'"
    return f


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for name in ("none", "heuristic_gate"):
        arm = root / name
        path = arm / "real_simulator_g3.mp4"
        assert hashes(path)["git_blob_sha1"] == EXPECTED_BLOBS[name]
        status = json.loads((arm / "run_status.json").read_text())
        frames = [json.loads(line) for line in (arm / "frames.jsonl").read_text().splitlines()]
        pr = probe(path)
        video = next(s for s in pr["streams"] if s["codec_type"] == "video")
        assert video["r_frame_rate"] == video["avg_frame_rate"] == "10/1"
        assert (video["width"], video["height"]) == (320, 240)
        assert int(video["nb_frames"]) == status["frames"] == len(frames)
        assert [f["step"] for f in frames] == list(range(0, len(frames) * 5, 5))
        assert status["source_commit"] == SOURCE_COMMIT and status["matched_seed"] == 1
        assert status["goal_reached"] is True and status["last_reason"] == "goal_reached"
        assert status["fault_onset_evaluation_only"] == 200 and status["fault_return_evaluation_only"] == 900
        decode = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True)
        assert decode.returncode == 0 and not decode.stderr
        inputs[name] = {"path": str(path), "hashes": hashes(path), "ffprobe": pr,
            "run_status_hashes": hashes(arm / "run_status.json"), "frames_jsonl_hashes": hashes(arm / "frames.jsonl"),
            "video_frames": int(video["nb_frames"]), "last_sampled_control_tick": frames[-1]["step"],
            "ended_at_control_tick": status["ended_at_step"], "goal_reached": True,
            "decode_exit_code": decode.returncode, "decode_errors": decode.stderr}
    longest = inputs["none"]["video_frames"]
    shorter = inputs["heuristic_gate"]["video_frames"]
    assert (longest, shorter) == (232, 223)
    held = longest - shorter
    frame_sequence_checks = {}
    for name in ("none", "heuristic_gate"):
        source_digests = decoded_frame_digests(inputs[name]["path"])
        check_filter = "fps=10," + (f"tpad=stop_mode=clone:stop={held}," if name == "heuristic_gate" else "") + "setpts=N/(10*TB)"
        prepared_digests = decoded_frame_digests(inputs[name]["path"], check_filter)
        assert len(prepared_digests) == longest
        assert prepared_digests[:len(source_digests)] == source_digests
        assert all(d == source_digests[-1] for d in prepared_digests[len(source_digests):])
        frame_sequence_checks[name] = {"source_decoded_frames": len(source_digests),
            "prepared_decoded_frames": len(prepared_digests), "source_prefix_identical": True,
            "all_padded_frames_equal_final_source_frame": True,
            "source_frame_digest_sequence_sha256": hashlib.sha256("\n".join(source_digests).encode()).hexdigest(),
            "prepared_frame_digest_sequence_sha256": hashlib.sha256("\n".join(prepared_digests).encode()).hexdigest()}
    filters = [
        "[0:v]fps=10,setpts=N/(10*TB),scale=640:480:flags=lanczos,setsar=1[left]",
        f"[1:v]fps=10,tpad=stop_mode=clone:stop={held},setpts=N/(10*TB),scale=640:480:flags=lanczos,setsar=1[right]",
    ]
    labels = [
        "[left][right]hstack=inputs=2:shortest=1,pad=1280:720:0:125:color=0x0F172A",
        draw("G1 depth-guided navigation under actuator uncertainty", 24, 17, 27, bold=True),
        draw("Actual MuJoCo recordings | Development seed 1 | n = 1 pair | Original 10 fps", 25, 57, 18, "0xCBD5E1"),
        draw("CORRECTION OFF", 25, 94, 22, bold=True),
        draw("FROZEN HEURISTIC", 665, 94, 22, "0x7DD3FC", bold=True),
        "drawbox=x=639:y=125:w=2:h=480:color=0xE2E8F0:t=fill",
        draw("Initial gain 1.00 (evaluation label)", 25, 620, 22, enable="lt(t,4)"),
        draw("Hidden gain 0.70 (evaluation label)", 25, 620, 22, "0xFCD34D", enable="gte(t,4)*lt(t,18)"),
        draw("Gain restored to 1.00 (evaluation label)", 25, 620, 22, "0x86EFAC", enable="gte(t,18)"),
        draw("Synchronized simulation timeline", 665, 620, 21, "0xCBD5E1", enable=f"lt(n,{shorter})"),
        draw("Goal reached; final frame held", 665, 620, 22, "0xFCD34D", enable=f"gte(n,{shorter})", bold=True),
        draw("Both runs reached the goal. One development pair does not establish comparative reliability.", 25, 660, 18, "0xCBD5E1"),
        draw("Source 7ea45d1 | Results 55dfa2d | Same seed, approximate pairing | No new simulation", 25, 693, 14, "0x94A3B8"),
    ]
    filters.append(",".join(labels) + "[v]")
    graph = ";\n".join(filters)
    filter_path = out / "g3_comparison_filter.txt"
    filter_path.write_text(graph + "\n")
    output = out / "g3_development_comparison.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-y", "-i", inputs["none"]["path"], "-i", inputs["heuristic_gate"]["path"],
        "-filter_complex_script", str(filter_path), "-map", "[v]", "-an", "-r", "10", "-frames:v", str(longest),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-metadata", "title=G3 actual simulation comparison - one development pair", str(output)]
    made = subprocess.run(cmd, capture_output=True, text=True)
    (out / "ffmpeg_composite.log").write_text(made.stderr)
    if made.returncode:
        raise RuntimeError(made.stderr)
    final_probe = probe(output)
    stream = next(s for s in final_probe["streams"] if s["codec_type"] == "video")
    assert int(stream["nb_frames"]) == longest and stream["avg_frame_rate"] == "10/1"
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert output.stat().st_size < 5_000_000
    decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], capture_output=True, text=True)
    assert decoded.returncode == 0 and not decoded.stderr
    previews = []
    for frame in (0, 100, 180, 222, 223, 231):
        preview = out / f"preview_frame_{frame:03d}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-y", str(preview)], check=True)
        previews.append({"frame": frame, "shared_simulation_time_s": frame / 10, "filename": preview.name, "hashes": hashes(preview)})
    audit = {"kind": "AUTHENTIC_ARCHIVED_SIMULATOR_VIDEO_COMPOSITION", "result_commit": RESULT_COMMIT,
        "simulation_source_commit": SOURCE_COMMIT, "simulation_runs_added": 0, "generated_simulation_frames": 0,
        "description": "Two existing actual simulator MP4s, spatially upscaled and annotated, synchronized by original 10 fps cadence. No temporal interpolation or speed changes.",
        "limitation": "One seed/development pair; same seed is approximate pairing. No full-body collision or reliability claim.",
        "timeline": {"fps": 10, "control_hz": 50, "capture_every_control_ticks": 5,
            "output_frames": longest, "output_duration_s": longest / 10,
            "fault_onset_s": 4.0, "gain_restoration_s": 18.0,
            "gate_final_original_frame_index": shorter - 1, "gate_final_original_frame_time_s": (shorter - 1) / 10,
            "held_gate_frame_count": held, "held_gate_frame_indices": list(range(shorter, longest)),
            "held_gate_interval_s": [shorter / 10, longest / 10],
            "held_frame_label": "Goal reached; final frame held",
            "none_last_sampled_frame_precedes_logged_goal_tick": True},
        "inputs": inputs, "frame_sequence_checks": frame_sequence_checks,
        "output": {"filename": output.name, "hashes": hashes(output), "ffprobe": final_probe,
            "decode_exit_code": decoded.returncode, "decode_errors": decoded.stderr},
        "ffmpeg_command_argv": cmd, "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "previews": previews}
    (out / "g3_video_comparison_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    audit = run(a.results_root, a.out)
    print(json.dumps({"output": audit["output"]["filename"], "bytes": audit["output"]["hashes"]["bytes"],
        "frames": audit["timeline"]["output_frames"], "duration_s": audit["timeline"]["output_duration_s"],
        "held_gate_frame_count": audit["timeline"]["held_gate_frame_count"]}, indent=2))
