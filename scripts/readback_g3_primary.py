#!/usr/bin/env python3
"""Independent B2-rule readback of immutable published G3 result blobs.

Uses only the Python standard library and Git object reads. No evaluator, adapter,
controller, or earlier metric implementation is imported. Original audit values
are read only after recomputation, for comparison and historical preservation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


def reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=reject_duplicates)


def all_numbers_finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(all_numbers_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(all_numbers_finite(v) for v in value)
    return True


def window_measurement(rows, start, end):
    """Eligibility depends on this window; timeout/later outcomes are separate."""
    window = [r for r in rows if start <= r["tick"] < end]
    complete = [r["tick"] for r in window] == list(range(start, end))
    finite = bool(window) and all(
        r.get("finite") is True
        and not r.get("nonfinite_fields")
        and all_numbers_finite(r)
        and len(r.get("command", [])) == 3
        and len(r.get("velocity_body_post_mps", [])) == 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                for v in r["command"] + r["velocity_body_post_mps"])
        for r in window
    )
    fall_free = all(r.get("fell") is False and r.get("parent_done") is False
                    for r in window)
    contact_free = all(r.get("cylinder_contact") is False
                       and isinstance(r.get("contact_flags"), list)
                       and len(r["contact_flags"]) == 4
                       and all(flag is False for flag in r["contact_flags"])
                       for r in window)
    eligible = complete and finite and fall_free and contact_free
    forward_errors = [(r["velocity_body_post_mps"][0] - r["command"][0]) ** 2
                      for r in window] if finite else []
    observed_mse = math.fsum(forward_errors) / len(window) if forward_errors else None
    return {
        "window_ticks": [start, end], "observed_window_ticks": len(window),
        "expected_window_ticks": end - start, "window_complete": complete,
        "window_finite": finite, "window_fall_free": fall_free,
        "window_contact_free": contact_free, "b2_primary_eligible": eligible,
        "b2_primary_forward_mse_m2_s2": observed_mse if eligible else None,
        "b2_primary_forward_rmse_mps": math.sqrt(observed_mse) if eligible else None,
        "observed_window_forward_mse_diagnostic_m2_s2": observed_mse,
    }


class PublishedBlobs:
    def __init__(self, repo, revision, run_path):
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("revision must be an immutable full 40-character commit SHA")
        self.repo, self.revision, self.provenance = repo, revision, []
        raw = self.git("ls-tree", "-r", "-z", revision, "--", run_path)
        self.entries = {}
        for record in raw.split(b"\0"):
            if not record:
                continue
            metadata, path = record.split(b"\t", 1)
            _mode, kind, sha = metadata.decode().split()
            if kind == "blob":
                self.entries[path.decode()] = sha

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args])

    def read(self, path):
        sha = self.entries[path]
        raw = self.git("cat-file", "blob", sha)
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if actual != sha:
            raise ValueError(f"Git blob mismatch: {path}")
        self.provenance.append({"path": path, "git_blob_sha": sha,
                                "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
        return raw

    def json(self, path):
        return decode(self.read(path))


def audit(repo, revision, run_path):
    blobs = PublishedBlobs(repo, revision, run_path)
    manifest = blobs.json(f"{run_path}/execution_manifest.json")
    status = blobs.json(f"{run_path}/screen_status.json")
    start, end = manifest["metrics"]["fault_window"]
    episodes, missing, errors = [], [], []
    plan_paths = {
        "G3-INSTRUMENTED-SCREEN-20261128": "docs/adaptive_execution/G3_INSTRUMENTED_SCREEN_20261128.json",
        "G3-B2-MULTISEED-20261129": "docs/adaptive_execution/G3_B2_MULTISEED_20261129.json",
    }
    plan_path = plan_paths[manifest["protocol_id"]]
    source_blobs = PublishedBlobs(repo, manifest["source_commit"], plan_path)
    plan_bytes = source_blobs.read(plan_path)
    pinned_plan = decode(plan_bytes)
    actual_plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    if actual_plan_sha256 != manifest["plan_sha256"]:
        errors.append("execution manifest plan SHA256 does not match the pinned-source plan blob")
    for field in ("arms", "common", "metrics", "checkpoint_tree_sha256", "heuristic_sha256", "split", "protocol_id"):
        if pinned_plan.get(field) != manifest.get(field):
            errors.append(f"execution manifest {field} differs from the pinned-source plan")
    plan_errors = list(errors)
    for arm in manifest["arms"]:
        episode_id = arm["id"]
        directory = f"{run_path}/{arm.get('directory', episode_id)}"
        required = [f"{directory}/{name}" for name in
                    ("control_trace.jsonl", "run_status.json", "episode_manifest.json", "config.json")]
        absent = [p for p in required if p not in blobs.entries]
        if absent:
            missing.append({"episode_id": episode_id, "missing_paths": absent})
            continue
        trace_raw = blobs.read(required[0])
        rows = [decode(line) for line in trace_raw.splitlines() if line.strip()]
        run = blobs.json(required[1])
        episode_manifest = blobs.json(required[2])
        config = blobs.json(required[3])
        issues = []
        if any(type(r.get("tick")) is not int for r in rows) or [r.get("tick") for r in rows] != list(range(len(rows))):
            issues.append("ticks are not contiguous, ordered, unique, and zero-based")
        for label, value, expected in [
            ("status length", run.get("executed_control_steps"), len(rows)),
            ("status source", run.get("source_commit"), manifest["source_commit"]),
            ("manifest source", episode_manifest.get("source_commit"), manifest["source_commit"]),
            ("status seed", run.get("matched_seed"), arm["seed"]),
            ("config seed", config.get("seed"), arm["seed"]),
            ("status adapter", run.get("adapter_method"), arm["adapter"]),
            ("config adapter", config.get("adapter"), arm["adapter"]),
            ("config gain", config.get("fault_gain"), arm["fault_gain"]),
            ("config onset", config.get("fault_onset"), start),
            ("config restoration", config.get("fault_return"), end),
            ("config horizon", config.get("steps"), manifest["common"]["steps"]),
            ("manifest checkpoint", episode_manifest.get("checkpoint_tree_sha256"), manifest["checkpoint_tree_sha256"]),
            ("manifest heuristic", episode_manifest.get("heuristic_file_sha256"), manifest["heuristic_sha256"]),
        ]:
            if value != expected:
                issues.append(f"{label} mismatch: {value!r} != {expected!r}")
        measurement = window_measurement(rows, start, end)
        fell = any(r.get("fell") or r.get("parent_done") for r in rows)
        contacts = sum(bool(r.get("cylinder_contact") or any(r.get("contact_flags", []))) for r in rows)
        if bool(run.get("fell")) != fell:
            issues.append("status fall disagrees with trace")
        if run.get("physical_contact_ticks") != contacts:
            issues.append("status contact count disagrees with trace")
        last = rows[-1] if rows else {}
        goal = run.get("goal_reached") is True
        coords = last.get("pose_post_xyz", [])
        if len(coords) >= 2 and all(isinstance(v, (float, int)) and not isinstance(v, bool)
                                    and math.isfinite(v) for v in coords[:2]):
            x, y = coords[:2]
            distance = math.hypot(config["goal_x"] - x, y)
            reported_distance = run.get("final_goal_distance_m")
            if not isinstance(reported_distance, (float, int)) or not math.isfinite(reported_distance) or abs(distance - reported_distance) > 1e-10:
                issues.append("goal distance does not reproduce from final pose")
        else:
            distance = None
        nonfinite = sum(r.get("finite") is not True or bool(r.get("nonfinite_fields")) or not all_numbers_finite(r) for r in rows)
        outcome = "nonfinite" if nonfinite else "fall" if fell else "contact" if contacts else "goal" if goal else "timeout" if run.get("timeout") else run.get("last_reason", "other")
        window = [r for r in rows if start <= r["tick"] < end]
        planar = None
        if window and measurement["window_finite"] and (measurement["window_complete"] or last.get("terminated")):
            observed = [min(4.0, sum((r["velocity_body_post_mps"][j] - r["command"][j]) ** 2 for j in (0, 1))) for r in window]
            planar = (math.fsum(observed) + 4.0 * (end - start - len(window))) / (end - start)
        previous = None
        prior_path = f"{run_path}/{episode_id}_audit.json"
        if prior_path in blobs.entries:
            prior = blobs.json(prior_path)
            prior_observed = prior["phases"]["fault"]["forward_error_mps"]["mse"]
            actual = measurement["observed_window_forward_mse_diagnostic_m2_s2"]
            difference = actual - prior_observed if actual is not None and prior_observed is not None else None
            if difference is not None and abs(difference) > 1e-12:
                issues.append("recomputed MSE differs from original audit by more than 1e-12")
            previous = {"primary_eligible": prior["primary_eligible"],
                        "primary_forward_mse_m2_s2": prior["primary_forward_mse_m2_s2"],
                        "recomputed_minus_original_observed_mse": difference}
        measurement["window_rule_eligible"] = measurement["b2_primary_eligible"]
        if issues or plan_errors:
            measurement["b2_primary_eligible"] = False
            measurement["b2_primary_forward_mse_m2_s2"] = None
            measurement["b2_primary_forward_rmse_mps"] = None
        result = {"episode_id": episode_id, "seed": arm["seed"], "adapter": arm["adapter"],
                  "fault_gain": arm["fault_gain"], "outcome": outcome, "ticks": len(rows),
                  "last_reason": run.get("last_reason"),
                  "final_goal_distance_m": distance, "fell": fell, "contact_ticks": contacts,
                  "nonfinite_ticks": nonfinite,
                  **measurement, "bench_convention_capped_planar_loss_m2_s2": planar,
                  "original_published_audit": previous, "provenance_and_status_errors": issues}
        episodes.append(result)
        errors.extend(f"{episode_id}: {issue}" for issue in issues)
    return {
        "schema_version": 1, "results_revision": revision, "run_path": run_path,
        "readback_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime_source_commit": manifest["source_commit"], "protocol_id": manifest["protocol_id"],
        "executed_plan_verification": {
            "source_revision": manifest["source_commit"], "path": plan_path,
            "declared_sha256": manifest["plan_sha256"], "actual_sha256": actual_plan_sha256,
            "source_blobs": source_blobs.provenance,
        },
        "protocol_split": manifest["split"], "published_stage": status["stage"],
        "metric_rule": "Primary for every complete, finite, fall-free, configured-contact-free fault window; timeout does not withhold it. Events outside the window are separate outcomes.",
        "historical_note": "B2-rule values for the earlier screen are explicitly retrospective; original published eligibility and raw artifacts are preserved.",
        "contact_limit": "Four configured torso/pelvis/thigh contact flags at control endpoints; full-body/substep contact not measured.",
        "expected_episodes": len(manifest["arms"]), "read_episodes": len(episodes),
        "primary_eligible_episodes": sum(r["b2_primary_eligible"] for r in episodes),
        "control_ticks_read": sum(r["ticks"] for r in episodes),
        "missing_episodes": missing, "errors": errors,
        "readback_complete": not missing and not errors, "episodes": episodes,
        "source_blobs": blobs.provenance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--revision", required=True)
    parser.add_argument("--run-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.repo, args.revision, args.run_path.rstrip("/"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    columns = ["episode_id", "outcome", "ticks", "observed_window_ticks", "b2_primary_eligible",
               "b2_primary_forward_mse_m2_s2", "b2_primary_forward_rmse_mps",
               "bench_convention_capped_planar_loss_m2_s2", "final_goal_distance_m"]
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["episodes"])
    print(json.dumps({k: result[k] for k in ("expected_episodes", "read_episodes", "primary_eligible_episodes", "control_ticks_read", "readback_complete", "errors")}))
    return 1 if result["errors"] else 2 if result["missing_episodes"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
