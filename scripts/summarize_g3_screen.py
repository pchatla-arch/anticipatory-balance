#!/usr/bin/env python3
"""Post-run, retrospective summary of the frozen nine-episode G3 screen.

Refuses incomplete or unauditable input. Original raw files and original GPU
audits are read only. The new output directory contains a corrected re-audit,
an episode CSV, explicit all/leg/non-leg offset diagnostics, pairing diagnostics,
and two static scientific figures. No controller, threshold or experiment is run.
The one seed and two repeats do not constitute nine independent scenarios.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SOURCE = "3e76c94525952cd1c6ed0b3b455759a06809bc2e"
CORRECTED_AUDITOR_BASE = "b0abafeae365b87a61784c8793dfed7302e01a57"
PROTOCOL = "G3-INSTRUMENTED-SCREEN-20261128"
PHASES = ("pre_fault", "fault", "recovery")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def git_text(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def offset_statistics(rows, indices, epsilon=1e-4):
    finite = [r for r in rows if r["finite"]]
    if not indices:
        raise ValueError("Offset split cannot be empty")
    maxima = [max(abs(r["effective_offset_rad"][j]) for j in indices) for r in finite]
    values = [abs(r["effective_offset_rad"][j]) for r in finite for j in indices]
    return {"observed_ticks": len(rows), "numeric_valid_ticks": len(finite),
            "joint_count": len(indices), "nonzero_ticks": sum(x > epsilon for x in maxima),
            "nonzero_threshold_rad": epsilon,
            "max_abs_offset_rad": max(values) if values else None,
            "mean_jointwise_abs_offset_rad": statistics.fmean(values) if values else None,
            "mean_per_tick_max_abs_offset_rad": statistics.fmean(maxima) if maxima else None}


def temporal_gain_statistics(rows, indices, leg_mask):
    finite = [r for r in rows if r["finite"]]
    values = [r["gain_estimate_pre"][j] for r in finite for j in indices]
    errors = [abs(r["gain_estimate_pre"][j] - (r["hidden_gain_evaluation_only"] if leg_mask[j] else 1.0))
              for r in finite for j in indices]
    return {"temporal_mean_pre_decision_gain_estimate": statistics.fmean(values) if values else None,
            "temporal_mean_absolute_gain_error": statistics.fmean(errors) if errors else None,
            "final_post_update_gain_snapshot_mean":
                statistics.fmean(finite[-1]["gain_estimate_post"][j] for j in indices) if finite else None,
            "scope": "Temporal mean pools selected ticks and joints; final snapshot pools joints only."}


def retrospective_episode(report, rows, episode_manifest):
    masks = episode_manifest["leg_actuator_mask"]
    splits = {"all_joints": list(range(len(masks))),
              "leg_joints": [i for i, value in enumerate(masks) if value],
              "nonleg_joints": [i for i, value in enumerate(masks) if not value]}
    config = report["config"]
    windows = {"whole_episode": (0, config["steps"]),
               "pre_fault": (0, config["fault_onset"]),
               "fault": (config["fault_onset"], config["fault_return"]),
               "recovery": (config["fault_return"], config["steps"])}
    offsets, gains = {}, {}
    for phase, (start, stop) in windows.items():
        selected = [r for r in rows if start <= r["tick"] < stop]
        offsets[phase] = {name: offset_statistics(selected, ids) for name, ids in splits.items()}
        gains[phase] = {name: temporal_gain_statistics(selected, ids, masks) for name, ids in splits.items()}
    names = episode_manifest["actuator_joint_names"]
    per_joint = []
    for j, name in enumerate(names):
        values = [abs(r["effective_offset_rad"][j]) for r in rows if r["finite"]]
        per_joint.append({"joint": name, "leg": bool(masks[j]),
                          "peak_abs_offset_rad": max(values) if values else None,
                          "nonzero_ticks": sum(v > 1e-4 for v in values)})
    return {"episode_id": report["episode_id"], "offsets_by_phase_and_joint_split": offsets,
            "gain_estimate_by_phase_and_joint_split": gains,
            "per_joint_offsets": per_joint,
            "retrospective_note": "Additional diagnostics computed after seeing the screen. They do not change frozen primary metrics, outcomes, or runtime audits."}


def separation_statistics(left, right, start, end):
    pairs = [(a, b) for a, b in zip(left, right)
             if a["tick"] == b["tick"] and start <= a["tick"] < end
             and a["finite"] and b["finite"]]
    distance = [math.hypot(a["pose_pre_xyz"][0] - b["pose_pre_xyz"][0],
                           a["pose_pre_xyz"][1] - b["pose_pre_xyz"][1]) for a, b in pairs]
    return {"requested_tick_window_half_open": [start, end], "compared_ticks": len(distance),
            "rms_xy_separation_m": math.sqrt(statistics.fmean(x*x for x in distance)) if distance else None,
            "max_xy_separation_m": max(distance) if distance else None,
            "last_compared_tick": pairs[-1][0]["tick"] if pairs else None,
            "last_xy_separation_m": distance[-1] if distance else None}


def retrospective_pair(a, b, left, right):
    interventions = [r["tick"] for rows in (left, right) for r in rows
                     if r["finite"] and max(abs(v) for v in r["effective_offset_rad"]) > 1e-4]
    first = min(interventions) if interventions else None
    common_length = min(len(left), len(right))
    # Pre-state at the first intervention tick precedes that action, so include it.
    prefix_end = first + 1 if first is not None else common_length
    onset = a["config"]["fault_onset"]
    return {"left_episode_id": a["episode_id"], "right_episode_id": b["episode_id"],
            "pair_type": "repeat" if a["method"] == b["method"] else "method_comparison",
            "seed": a["seed"], "fault_gain": a["fault_gain"],
            "first_actual_intervention_tick_either_arm": first,
            "pre_intervention_positions": separation_statistics(left, right, 0, prefix_end),
            "pre_fault_positions": separation_statistics(left, right, 0, onset),
            "whole_common_observed_positions": separation_statistics(left, right, 0, common_length),
            "interpretation_limit": "Before-fault differences can follow healthy false intervention. Repeat differences measure these repetitions only, not a population noise bound."}


def episode_csv_row(report, extra):
    out, phases = report["outcomes"], report["phases"]
    full = extra["offsets_by_phase_and_joint_split"]["whole_episode"]
    row = {"episode_id": report["episode_id"], "method": report["method"],
           "gain": report["fault_gain"], "seed": report["seed"], "repetition": report["repetition"],
           "goal_reached": out["goal_reached"], "environment_fall_flag": out["environment_fall_flag"],
           "contact_ticks": out["physical_contact_ticks"], "timeout": out["timeout"],
           "termination_reason": out["last_reason"], "executed_ticks": report["executed_control_steps"],
           "goal_distance_m": out["goal_distance_m"], "primary_eligible": report["primary_eligible"],
           "primary_forward_mse_m2_s2": report["primary_forward_mse_m2_s2"],
           "primary_forward_rmse_mps": report["primary_forward_rmse_mps"]}
    for phase in PHASES:
        row[phase + "_observed_ticks"] = phases[phase]["observed_ticks"]
        row[phase + "_expected_ticks"] = phases[phase]["expected_ticks"]
        row[phase + "_observed_forward_rmse_mps_DIAGNOSTIC"] = phases[phase]["forward_error_mps"]["rmse"]
    for name, values in full.items():
        for key in ("nonzero_ticks", "max_abs_offset_rad", "mean_jointwise_abs_offset_rad",
                    "mean_per_tick_max_abs_offset_rad"):
            row[name + "_" + key] = values[key]
    wd = report["withdrawal"]
    row.update(withdrawal_applicable=wd["eligible_faulted_adaptive_episode"],
               withdrawal_observed_success=wd["success"],
               withdrawal_online_first_confirmation_latency_s=wd["online_first_hold_confirmation_latency_s"],
               withdrawal_retrospective_stable_tail_start_latency_s=wd["retrospective_stable_tail_start_latency_s"],
               withdrawal_recurrence=wd["recurrence_after_first_hold"])
    return row


def figures(reports, extra, traces, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    import numpy as np
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 140})
    colors = {"none": "#3c566e", "heuristic_gate": "#267e66", "estimated_inverse": "#965d9c"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
    for ax, gain, title in zip(axes, (1.0, 0.7, 0.55), ("Healthy", "Gain 0.70 + restoration", "Gain 0.55 + restoration")):
        for r in reports:
            if r["fault_gain"] != gain:
                continue
            data = traces[r["episode_id"]]
            points = [q["pose_pre_xyz"][:2] for q in data]
            if data:
                points.append(data[-1]["pose_post_xyz"][:2])
            xy = np.array(points)
            label = r["method"].replace("heuristic_gate", "gate").replace("estimated_inverse", "inverse")
            if r["repetition"]:
                label += " repeat"
            ax.plot(xy[:, 0], xy[:, 1], label=label, color=colors[r["method"]],
                    linestyle="--" if r["repetition"] else "-", linewidth=1.3, alpha=.9)
            ax.scatter(xy[-1, 0], xy[-1, 1], marker="o" if r["outcomes"]["goal_reached"] else "x",
                       color=colors[r["method"]], s=35)
        ax.add_patch(Circle((2.8, 0), .30, facecolor="#aaa7a0", edgecolor="#4a4a4a", alpha=.6))
        ax.add_patch(Circle((5, 0), .20, fill=False, edgecolor="#222", linewidth=1.2))
        ax.scatter([5], [0], marker="+", color="#222", s=30)
        ax.set(title=title, xlabel="World x (m)", ylabel="World y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=.18)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("One development seed: recorded trajectories and outcomes\nCircle endpoint = goal reached; cross = task failure. Gray disk = physical cylinder.", fontsize=11)
    fig.savefig(out / "trajectories.png", dpi=180)
    fig.savefig(out / "trajectories.pdf")
    plt.close(fig)

    labels = [r["episode_id"].replace("healthy", "H").replace("moderate", "0.70").replace("severe", "0.55").replace("_", "\n")
              + f"\n{r['phases']['fault']['observed_ticks']}/{r['phases']['fault']['expected_ticks']} ticks"
              for r in reports]
    x = np.arange(len(reports))
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True, sharex=True)
    def outcome(r):
        o = r["outcomes"]
        return "fall flag" if o["environment_fall_flag"] else "contact" if o["physical_contact_ticks"] else "goal" if o["goal_reached"] else "timeout" if o["timeout"] else "other stop"
    outcome_colors = {"goal": "#267e66", "timeout": "#b17b2c", "fall flag": "#a83f38", "contact": "#965d9c", "other stop": "#7a7a7a"}
    axes[0].bar(x, [r["executed_control_steps"] * r["dt_s"] for r in reports],
                color=[outcome_colors[outcome(r)] for r in reports])
    for i, r in enumerate(reports):
        axes[0].text(i, r["executed_control_steps"] * r["dt_s"] + .35, outcome(r),
                     ha="center", va="bottom", fontsize=8)
    axes[0].set(ylabel="Observed duration (s)", ylim=(0, 28), title="Task outcomes first; all nine scheduled episodes retained")
    phase_colors = ("#8b9299", "#3b7fb5", "#b49a54")
    for j, (phase, color) in enumerate(zip(PHASES, phase_colors)):
        y = [r["phases"][phase]["forward_error_mps"]["rmse"] for r in reports]
        axes[1].bar(x + (j-1)*.24, [v if v is not None else np.nan for v in y], width=.24,
                    label=phase.replace("fault", "reference window") if phase == "fault" else phase.replace("_", " "), color=color)
    axes[1].set(ylabel="Observed forward RMSE (m/s)", title="Observed phase diagnostics; incomplete windows and task failures have no primary scalar")
    axes[1].legend(ncol=3, fontsize=8)
    for j, (split, label, color) in enumerate((("all_joints", "All 29 joints", "#3c566e"),
                                              ("leg_joints", "12 leg joints", "#267e66"),
                                              ("nonleg_joints", "17 other joints", "#965d9c"))):
        axes[2].bar(x + (j-1)*.24,
                    [extra[r["episode_id"]]["offsets_by_phase_and_joint_split"]["whole_episode"][split]["mean_per_tick_max_abs_offset_rad"] for r in reports],
                    width=.24, label=label, color=color)
    axes[2].set(ylabel="Mean per-tick max |offset| (rad)", title="Retrospective applied-correction scope diagnostics")
    axes[2].legend(ncol=3, fontsize=8)
    axes[2].set_xticks(x, labels)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Frozen G3 development screen — one seed, two explicit repeats\nDescriptive measurements; no population reliability or superiority claim", fontsize=12)
    fig.savefig(out / "outcome_phase_diagnostics.png", dpi=180)
    fig.savefig(out / "outcome_phase_diagnostics.pdf")
    plt.close(fig)


def summarize(manifest_path, results_root, out, results_commit, make_figures=True):
    manifest_path, results_root, out = Path(manifest_path), Path(results_root), Path(out)
    manifest = load_json(manifest_path)
    if manifest.get("protocol_id") != PROTOCOL or len(manifest.get("arms", [])) != 9:
        raise ValueError("This summary is specific to the registered nine-episode development screen")
    if manifest.get("source_commit") != RUNTIME_SOURCE:
        raise ValueError("Runtime source differs from this frozen screen")
    if len(results_commit) != 40 or any(c not in "0123456789abcdef" for c in results_commit):
        raise ValueError("An immutable 40-character results commit is required")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be new/empty; preserve previous analyses")
    audit_file = ROOT / "scripts/audit_g3_instrumented.py"
    # Pin the corrected auditor independently of any newer documentation commits.
    expected_audit = subprocess.check_output(["git", "-C", str(ROOT), "show",
                                              CORRECTED_AUDITOR_BASE + ":scripts/audit_g3_instrumented.py"])
    if hashlib.sha256(expected_audit).hexdigest() != sha256(audit_file):
        raise ValueError("Auditor bytes differ from corrected analyzer b0abafe; review a new analysis revision")
    spec = importlib.util.spec_from_file_location("screen_postrun_audit", audit_file)
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    audit = auditor.audit_batch(manifest_path, results_root)
    if not audit["audit_pass"] or not audit["execution_complete"] or audit["scheduled_episodes"] != 9:
        raise ValueError("Nine complete, valid episode records required before aggregate post-run summary")
    reports = audit["episodes"]
    results_repo = Path(git_text(results_root, "rev-parse", "--show-toplevel"))
    def verify_result_file(path):
        relative = Path(path).resolve().relative_to(results_repo).as_posix()
        committed = subprocess.check_output(["git", "-C", str(results_repo), "show", results_commit + ":" + relative])
        if hashlib.sha256(committed).hexdigest() != sha256(path):
            raise ValueError("Input differs from the declared immutable results commit: " + relative)
    verify_result_file(manifest_path)
    traces, extra = {}, {}
    for r in reports:
        p = Path(r["directory"])
        for name in (*r["raw_file_sha256"], "frames.jsonl"):
            verify_result_file(p / name)
        if r["config"].get("render_video"):
            verify_result_file(p / "real_simulator_g3.mp4")
        data = read_rows(p / "control_trace.jsonl")
        traces[r["episode_id"]] = data
        extra[r["episode_id"]] = retrospective_episode(r, data, load_json(p / "episode_manifest.json"))
    pairing = []
    for a, b in itertools.combinations(reports, 2):
        if a["seed"] != b["seed"] or a["fault_gain"] != b["fault_gain"]:
            continue
        if a["method"] == b["method"] or a["repetition"] == b["repetition"] == 0:
            pairing.append(retrospective_pair(a, b, traces[a["episode_id"]], traces[b["episode_id"]]))
    summarizer_revision = git_text(ROOT, "rev-parse", "HEAD")
    try:
        committed_summarizer = subprocess.check_output(["git", "-C", str(ROOT), "show",
                                                        summarizer_revision + ":scripts/summarize_g3_screen.py"], stderr=subprocess.DEVNULL)
        summarizer_tracked = hashlib.sha256(committed_summarizer).hexdigest() == sha256(__file__)
    except subprocess.CalledProcessError:
        summarizer_tracked = False
    provenance = {"runtime_source_commit": RUNTIME_SOURCE,
                  "corrected_auditor_commit": CORRECTED_AUDITOR_BASE,
                  "corrected_auditor_sha256": sha256(audit_file), "results_commit": results_commit,
                  "summarizer_source_commit": summarizer_revision,
                  "summarizer_file_sha256": sha256(__file__),
                  "summarizer_bytes_match_recorded_commit": summarizer_tracked,
                  "tracked_worktree_dirty": bool(git_text(ROOT, "status", "--porcelain", "--untracked-files=no")),
                  "execution_manifest_sha256": sha256(manifest_path),
                  "protocol_id": PROTOCOL,
                  "raw_inputs": {r["episode_id"]: r["raw_file_sha256"] for r in reports}}
    rows = [episode_csv_row(r, extra[r["episode_id"]]) for r in reports]
    summary = {"schema_version": 1, "provenance": provenance, "scheduled_episodes": 9,
               "independent_seed_count": audit["independent_seed_count"],
               "distinct_condition_cells": 7, "explicit_repeat_episodes": 2,
               "outcome_counts": audit["outcome_counts"],
               "primary_eligible_episodes": [r["episode_id"] for r in reports if r["primary_eligible"]],
               "primary_null_episodes": [r["episode_id"] for r in reports if not r["primary_eligible"]],
               "episodes": extra, "pairing_diagnostics": pairing,
               "analysis_scope": "Frozen outcomes/primary metrics retained. Additional joint-scope and pairing diagnostics are retrospective. No retuning, simulation, or metric replacement.",
               "correction_note": "Original runtime audit phase effective_max_abs_rad covered leg joints only despite generic name. Corrected auditor uses all joints and adds effective_max_abs_leg_rad. Original raw/runtime audit files remain unchanged.",
               "limits": ["One development seed; repeats do not add independent scenarios.",
                          "Task failures and incomplete windows have null primary scalars; observed errors are descriptive.",
                          "Closed-loop commands differ with trajectories; arrival time or distance alone does not establish adaptation benefit.",
                          "Configured endpoint contact coverage is torso, pelvis and two thighs, not full-body substep clearance.",
                          "Environment fall flags are not visual or hardware safety certification.",
                          "Stable-to-end withdrawal is retrospective; online confirmation requires the full quiet window.",
                          "This screen does not complete or replace the original 72-episode study."]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "corrected_independent_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out / "retrospective_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out / "episode_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if make_figures:
        figures(reports, extra, traces, out)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--results-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    summary = summarize(args.manifest, args.results_root, args.out, args.results_commit, not args.no_figures)
    print(json.dumps({"out": str(args.out), "outcomes": summary["outcome_counts"],
                      "independent_seed_count": summary["independent_seed_count"]}, sort_keys=True))


if __name__ == "__main__":
    main()
