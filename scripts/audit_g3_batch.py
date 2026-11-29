#!/usr/bin/env python3
"""Independent audit of a G3-B1 navigation batch (docs/adaptive_execution/G3_BATCH_PROTOCOL.json).

Reads only result files (config.json, run_status.json, ticks.jsonl, batch_manifest.json); imports no
controller code. Checks every run against the protocol, computes the pre-declared metrics, and writes
batch_audit.json and batch_audit.md next to the runs. Missing or failed runs are listed, never filled in.

  python scripts/audit_g3_batch.py --root results/g3_batch_20261129_abc1234 \
      --protocol docs/adaptive_execution/G3_BATCH_PROTOCOL.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LOSS_CAP = 4.0
WITHDRAWN_RAD = 0.01


def load_ticks(path: Path):
    ticks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [t["tick"] for t in ticks]
    if ids != list(range(len(ids))):
        raise ValueError(f"{path}: ticks are not 0..n-1 without gaps")
    return ticks


def window_loss(ticks, onset, ret, ended_tick, steps):
    """Mean capped tracking error over [onset, ret); ticks after the run ended count as the cap."""
    by = {t["tick"]: t for t in ticks}
    total = 0.0
    for k in range(onset, ret):
        if k in by and (ended_tick is None or k <= ended_tick):
            total += min(float(by[k]["tracking_sq_error"]), LOSS_CAP)
        else:
            total += LOSS_CAP
    return total / (ret - onset)


def audit_run(root: Path, name: str, arm: dict, seed: int, reg: dict):
    d = root / name
    out = {"run": name, "seed": seed, "arm": arm["arm"], "present": d.is_dir(), "problems": []}
    if not d.is_dir():
        out["problems"].append("missing run directory")
        return out
    try:
        config = json.loads((d / "config.json").read_text())
        status = json.loads((d / "run_status.json").read_text())
    except FileNotFoundError as exc:
        out["problems"].append(f"missing {exc.filename}")
        return out
    expect = {"seed": seed, "adapter": arm["adapter"], "fault_gain": arm["fault_gain"],
              "steps": reg["control_ticks"], "fault_onset": reg["fault_onset_tick"],
              "fault_return": reg["fault_return_tick"], "goal_x": 5.0, "obstacle_x": 2.8,
              "depth_res": 96, "capture_every": 5, "tick_log": True}
    for k, v in expect.items():
        if config.get(k) != v and not (isinstance(v, float) and abs(float(config.get(k, -1)) - v) < 1e-9):
            out["problems"].append(f"config {k}={config.get(k)!r}, protocol {v!r}")
    out["source_commit"] = status.get("source_commit")
    out["result"] = status.get("result")
    if status.get("result") == "FAILED_OR_INCOMPLETE" or "error" in status:
        out["problems"].append(f"run did not complete: {status.get('error_type')} {status.get('error', '')[:120]}")
    tick_path = d / "ticks.jsonl"
    if not tick_path.is_file():
        out["problems"].append("missing ticks.jsonl")
        return out
    ticks = load_ticks(tick_path)
    onset, ret = reg["fault_onset_tick"], reg["fault_return_tick"]
    ended = status.get("ended_at_step")
    out.update({
        "ticks_logged": len(ticks),
        "ended_at_tick": ended,
        "last_reason": status.get("last_reason"),
        "goal_reached": bool(status.get("goal_reached")),
        "fell": bool(status.get("fell", False)) or any(t.get("fell") for t in ticks),
        "termination_tick": status.get("termination_tick"),
        "physical_contact_ticks": status.get("physical_contact_ticks"),
        "collision_frames": status.get("collision_frames"),
        "ticks_alive_in_window": sum(1 for t in ticks if onset <= t["tick"] < ret),
        "tracking_loss_window": window_loss(ticks, onset, ret, ended, reg["control_ticks"]),
        "elapsed_wall_s": status.get("elapsed_wall_s"),
    })
    win = [t for t in ticks if onset <= t["tick"] < ret]
    # path length ratio and clearance (evaluation only) from the logged pose and the stride-5 frames
    xy = [(float(t["x"]), float(t["y"])) for t in ticks if "x" in t]
    path_len = sum(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 for a, b in zip(xy, xy[1:]))
    straight = ((5.0 - xy[0][0]) ** 2 + (0.0 - xy[0][1]) ** 2) ** 0.5 if xy else None
    out["path_length_m"] = path_len
    out["path_length_ratio"] = (path_len / straight) if straight else None
    frames_path = d / "frames.jsonl"
    if frames_path.is_file():
        frames = [json.loads(l) for l in frames_path.read_text().splitlines() if l.strip()]
        dist = [float(f["ground_truth_distance_evaluation_only"]) for f in frames if "ground_truth_distance_evaluation_only" in f]
        out["min_clearance_m_evaluation_only"] = (min(dist) - 0.30) if dist else None
        est_err = [((f["estimated_xy"][0] - 2.8) ** 2 + (f["estimated_xy"][1] - 0.0) ** 2) ** 0.5
                   for f in frames if f.get("estimated_xy")]
        out["obstacle_estimate_error_m_mean"] = (sum(est_err) / len(est_err)) if est_err else None
    by_reason = {}
    for t in win:
        r = t.get("navigator_reason", "?")
        by_reason.setdefault(r, []).append(float(t["body_forward_mps"]) - float(t["command_forward_mps"]))
    out["speed_error_by_reason"] = {r: {"n": len(v), "mean": sum(v) / len(v)} for r, v in by_reason.items()}
    if arm["adapter"] == "heuristic_gate":
        g = {k: next((t["gain_estimate_leg_mean"] for t in ticks if t["tick"] == k), None) for k in (300, 600, 899)}
        out["gain_estimate_leg_mean_at"] = g
        out["hidden_gain_evaluation_only"] = arm["fault_gain"]
        counts = [0] * 6
        for t in win:
            c = t.get("gate_reason_leg_counts")
            if c:
                counts = [a + b for a, b in zip(counts, c)]
        tot = sum(counts) or 1
        out["gate_reason_share_window"] = {n: c / tot for n, c in zip(
            ("apply", "few_samples", "residual", "excitation", "dead_band", "stale"), counts)}
        healthy = [t for t in ticks if t["tick"] < onset or t["tick"] >= ret]
        out["spurious_offset_leg_mean_abs_rad"] = (
            sum(float(t["effective_offset_leg_mean_abs_rad"]) for t in healthy) / len(healthy) if healthy else None)
        out["adaptation_latency_ticks"] = next(
            (t["tick"] - onset for t in win if float(t["effective_offset_max_abs_rad"]) > WITHDRAWN_RAD), None)
        after = [t for t in ticks if t["tick"] >= ret]
        wd = next((t["tick"] - ret for t in after if float(t["effective_offset_max_abs_rad"]) < WITHDRAWN_RAD), None)
        out["withdrawal_ticks_after_return"] = wd if after else None
        ages = [t["newest_packet_age_steps"] + 1 for t in win if t.get("newest_packet_age_steps") is not None]
        hist = {}
        for a in ages:
            hist[a] = hist.get(a, 0) + 1
        out["decision_age_hist"] = {str(k): v for k, v in sorted(hist.items())}
    return out


def paired(rows_a, rows_b, key="tracking_loss_window", n_boot=5000, seed=0):
    """Same-seed differences a - b over seeds present in both; mean and paired bootstrap interval."""
    by_a = {r["seed"]: r for r in rows_a if key in r}
    by_b = {r["seed"]: r for r in rows_b if key in r}
    seeds = sorted(set(by_a) & set(by_b))
    diffs = [by_a[s][key] - by_b[s][key] for s in seeds]
    if not diffs:
        return {"seeds": seeds, "mean": None}
    rnd = random.Random(seed)
    means = sorted(sum(rnd.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"seeds": seeds, "diffs": diffs, "mean": sum(diffs) / len(diffs),
            "ci95": [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, default=Path("docs/adaptive_execution/G3_BATCH_PROTOCOL.json"))
    args = ap.parse_args(argv)
    proto = json.loads(args.protocol.read_text())
    reg = proto["registration"]
    manifest = json.loads((args.root / "batch_manifest.json").read_text()) if (args.root / "batch_manifest.json").is_file() else None
    runs = []
    for seed in reg["seeds"]:
        for arm in reg["arms"]:
            runs.append(audit_run(args.root, f"s{seed}_{arm['arm']}", arm, seed, reg))
    commits = {r.get("source_commit") for r in runs if r.get("source_commit")}
    by_arm = {}
    for r in runs:
        by_arm.setdefault(r["arm"], []).append(r)
    summary = {}
    for arm, rows in by_arm.items():
        ok = [r for r in rows if r["present"] and not r["problems"]]
        summary[arm] = {
            "runs_ok": len(ok), "runs_expected": len(rows),
            "mean_tracking_loss_window": (sum(r["tracking_loss_window"] for r in ok) / len(ok)) if ok else None,
            "falls": sum(r["fell"] for r in ok), "goal_reached": sum(r["goal_reached"] for r in ok),
            "contacts": sum(int(r.get("physical_contact_ticks") or 0) > 0 for r in ok),
        }
    pairs = {"A2_gate_g0.70 - A1_none_g0.70": paired(by_arm.get("A2_gate_g0.70", []), by_arm.get("A1_none_g0.70", [])),
             "A4_gate_g0.55 - A3_none_g0.55": paired(by_arm.get("A4_gate_g0.55", []), by_arm.get("A3_none_g0.55", []))}
    audit = {"protocol": proto["id"], "root": str(args.root), "manifest": manifest,
             "source_commits_seen": sorted(commits), "single_source_commit": len(commits) == 1,
             "runs": runs, "summary_by_arm": summary, "same_seed_differences": pairs,
             "problems": [f"{r['run']}: {p}" for r in runs for p in r["problems"]]}
    (args.root / "batch_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    lines = [f"# G3-B1 batch audit: {args.root}", "",
             f"Source commits seen: {', '.join(sorted(commits)) or 'none'}; problems: {len(audit['problems'])}", "",
             "| Arm | Runs ok | Mean window loss | Falls | Goal reached | Contacts |", "|---|---:|---:|---:|---:|---:|"]
    for arm, s in summary.items():
        ml = "—" if s["mean_tracking_loss_window"] is None else f"{s['mean_tracking_loss_window']:.4f}"
        lines.append(f"| {arm} | {s['runs_ok']}/{s['runs_expected']} | {ml} | {s['falls']} | {s['goal_reached']} | {s['contacts']} |")
    lines += ["", "Same-seed differences on the window loss (gate minus none):", ""]
    for k, p in pairs.items():
        if p["mean"] is None:
            lines.append(f"- {k}: no complete pairs")
        else:
            lines.append(f"- {k}: mean {p['mean']:+.4f}, paired bootstrap 95% [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], seeds {p['seeds']}")
    if audit["problems"]:
        lines += ["", "Problems:", ""] + [f"- {p}" for p in audit["problems"]]
    (args.root / "batch_audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
