#!/usr/bin/env python3
"""Reproduce all 32 S1a episodes and phase diagnostics from immutable saved data.

No simulator, model fitting, online tuning, or cloud compute is invoked. Requires
NumPy. Input is the native-git bench_dev folder at result revision
896000b68aa9c7ea6efcd33ea33b4973ed629bb0.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULT_COMMIT = "896000b68aa9c7ea6efcd33ea33b4973ed629bb0"
SOURCE_COMMIT = "89b6d0dd31020f00032330c76684c727b1f697a0"
DT = 0.02
PHASES = (("walk", 0, 100), ("turn", 100, 200), ("stop", 200, 275), ("resume", 275, 400))


def fingerprint(path):
    raw = path.read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()}


def finite_mean(values):
    return float(np.mean(values)) if len(values) else None


def check_close(checks, name, calc, recorded, atol=2e-6):
    error = abs(float(calc) - float(recorded))
    checks[name] = {"recomputed": float(calc), "recorded": float(recorded), "absolute_difference": error}
    if error > atol:
        raise ValueError(f"{name}: {calc} != {recorded}, error {error}")


def analyze(root):
    with (root / "episodes.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32
    leg = np.asarray(json.loads((root / "actuators.json").read_text())["leg_mask"], dtype=bool)
    config = json.loads((root / "config.json").read_text())
    assert config["source_commit"] == SOURCE_COMMIT
    cells = defaultdict(list)
    for row in rows:
        cells[(row["family"], row["telemetry"], row["method"])].append(row)
    assert len(cells) == 16 and all(len(v) == 2 for v in cells.values())
    output = {"analysis": "All-32-row retrospective S1b audit; no new physics",
              "result_commit": RESULT_COMMIT, "source_commit": SOURCE_COMMIT,
              "csv_fingerprint": fingerprint(root / "episodes.csv"),
              "config_fingerprint": fingerprint(root / "config.json"),
              "dt_s": DT, "rows": len(rows), "trace_cells": len(cells),
              "definitions": {
                  "postfault_loss": "Mean saved capped planar squared velocity error over [onset, 400), units (m/s)^2; failure charged 4 for remainder by original evaluator.",
                  "harmful_offset_rad": "Mean across healthy observed ticks of MAX absolute effective offset across all 29 actuators; not a joint mean and not proof of physical harm.",
                  "withdrawal_steps": "First post-return tick with all |effective offsets| < 0.01 rad minus return tick; original metric does not require sustained withdrawal.",
                  "sustained_withdrawal_10_ticks": "First run of ten post-return observed ticks all below 0.01 rad; retrospective diagnostic.",
                  "last_postreturn_violation_delay": "Last observed post-return tick with any |effective offset| >= 0.01 rad, minus return tick; later recurrence after initial withdrawal is included.",
                  "approx_forward_travel_m": "Integral of logged post-step local pelvis vx; approximate heading-relative travel, not world displacement or goal progress.",
                  "requested_trace": "Historical trace named requested stores bounded adaptive_step_delta, not raw controller requested_offset.",
              },
              "caveats": [
                  "Two paired scenario IDs per family; descriptive development data, not held-out evidence or independent training runs.",
                  "No measured yaw-rate series or pelvis/world-pose trace; neither yaw tracking nor exact progress_m is reconstructable.",
                  "Healthy and fault families have different scenario IDs/commands and are not paired across families.",
                  "Same seed pairs do not guarantee bitwise-identical GPU physics.",
                  "The original 8-row audit numerical values reproduce; its CSV fingerprints refer to LF-normalized text, not committed CRLF bytes.",
              ],
              "episodes": [], "cells": [], "paired_heuristic_minus_none": []}
    for (family, telemetry, method), group in sorted(cells.items()):
        trace_name = f"trace_{family}_{telemetry}_{method}.npz"
        with np.load(root / trace_name, allow_pickle=False) as data:
            assert data["command"].shape == (400, 2, 3)
            group = sorted(group, key=lambda r: r["scenario_id"])
            episodes = []
            for i, row in enumerate(group):
                assert row["scenario_id"].endswith(f"env{i:05d}")
                onset, ret = int(data["onset"][i]), int(data["ret"][i])
                assert onset == int(row["onset_step"])
                assert int(row["return_step"]) == (ret if ret < 2**29 else -1)
                alive = data["alive"][:, i]
                assert bool(alive.all()) and row["fell"] == "False" and row["nonfinite"] == "False"
                cmd, vel = data["command"][:, i], data["velocity"][:, i]
                assert np.r_[0, np.flatnonzero(np.any(cmd[1:] != cmd[:-1], axis=1)) + 1, 400].tolist() == [0, 100, 200, 275, 400]
                loss = data["loss"][:, i]
                mag = np.abs(data["effective"][:, i]).max(axis=-1)
                bounded = data["requested"][:, i]
                healthy = ~data["gain_true_active"][:, i] & alive
                fault = ~healthy & alive
                checks = {}
                check_close(checks, "postfault_loss", np.mean(loss[onset:]), row["postfault_loss"])
                check_close(checks, "loss_from_velocity_max_error", np.max(np.abs(loss - np.minimum(np.sum((vel - cmd[:, :2])**2, axis=-1), 4.0))), 0)
                check_close(checks, "harmful_offset_rad", np.mean(mag[healthy]), row["harmful_offset_rad"])
                check_close(checks, "mean_applied_offset_rad", np.mean(mag[alive]), row["mean_applied_offset_rad"])
                check_close(checks, "max_correction_rad", np.abs(bounded).max(), row["max_correction_rad"])
                slew = np.abs(np.diff(bounded, axis=0, prepend=np.zeros_like(bounded[:1]))).max() / DT
                check_close(checks, "max_slew_rad_s", slew, row["max_slew_rad_s"])
                withdrawal = -1
                sustained = -1
                if ret < 400:
                    low = mag[ret:] < 0.01
                    where = np.flatnonzero(low)
                    withdrawal = int(where[0]) if len(where) else -1
                    if len(low) >= 10:
                        runs = np.flatnonzero(np.convolve(low.astype(int), np.ones(10, dtype=int), "valid") == 10)
                        sustained = int(runs[0]) if len(runs) else -1
                assert withdrawal == int(row["withdrawal_steps"])
                phases = []
                for name, start, end in PHASES:
                    window = slice(start, end)
                    e = vel[window] - cmd[window, :2]
                    post_start = max(start, onset)
                    phases.append({"phase": name, "first_tick": start, "end_tick_exclusive": end,
                        "command_vx_vy_yawrate": cmd[start].astype(float).tolist(),
                        "mean_vx_m_s": float(vel[window, 0].mean()),
                        "signed_forward_bias_m_s": float(e[:, 0].mean()),
                        "forward_mae_m_s": float(np.abs(e[:, 0]).mean()),
                        "forward_rmse_m_s": float(np.sqrt(np.mean(e[:, 0]**2))),
                        "mean_planar_squared_error": float(np.mean(np.sum(e**2, axis=1))),
                        "approx_forward_travel_m": float(vel[window, 0].sum() * DT),
                        "postonset_loss_contribution": float(loss[post_start:end].sum() / (400-onset)) if post_start < end else 0.0,
                        "mean_max_effective_offset_rad": float(mag[window].mean()),
                        "mean_estimated_leg_gain": float(data["g_hat"][window, i][:, leg].mean()),
                    })
                episode = {"family": family, "telemetry": telemetry, "method": method,
                    "scenario_id": row["scenario_id"], "onset_tick": onset,
                    "return_tick": ret if ret < 400 else None,
                    "reported_postfault_loss": float(row["postfault_loss"]),
                    "reported_progress_m": float(row["progress_m"]),
                    "reported_harmful_offset_rad": float(row["harmful_offset_rad"]),
                    "withdrawal_steps": withdrawal, "sustained_withdrawal_10_ticks": sustained,
                    "postreturn_offset_violation_fraction": float(np.mean(mag[ret:] >= 0.01)) if ret < 400 else None,
                    "last_postreturn_violation_delay": int(np.flatnonzero(mag[ret:] >= 0.01)[-1]) if ret < 400 and np.any(mag[ret:] >= 0.01) else None,
                    "postreturn_planar_loss": float(np.mean(loss[ret:])) if ret < 400 else None,
                    "fault_only_planar_loss": float(np.mean(loss[fault])) if fault.any() else None,
                    "healthy_max_offset_above_001_fraction": float(np.mean(mag[healthy] >= 0.01)),
                    "checks": checks, "phases": phases}
                episodes.append(episode)
                output["episodes"].append(episode)
            cell = {"family": family, "telemetry": telemetry, "method": method,
                "n": 2, "trace": trace_name, "trace_fingerprint": fingerprint(root / trace_name),
                "scenario_ids": [r["scenario_id"] for r in group],
                "mean_postfault_loss": finite_mean([float(r["postfault_loss"]) for r in group]),
                "mean_progress_m": finite_mean([float(r["progress_m"]) for r in group]),
                "mean_harmful_offset_rad": finite_mean([float(r["harmful_offset_rad"]) for r in group]),
                "falls": sum(r["fell"] == "True" for r in group),
                "withdrawal_steps": [e["withdrawal_steps"] for e in episodes],
                "sustained_withdrawal_10_ticks": [e["sustained_withdrawal_10_ticks"] for e in episodes],
                "phases": [{"phase": name, **{key: finite_mean([e["phases"][j][key] for e in episodes]) for key in
                  ("mean_vx_m_s", "signed_forward_bias_m_s", "forward_mae_m_s", "forward_rmse_m_s", "mean_planar_squared_error", "approx_forward_travel_m", "postonset_loss_contribution", "mean_max_effective_offset_rad", "mean_estimated_leg_gain")}}
                    for j, (name, _, _) in enumerate(PHASES)]}
            output["cells"].append(cell)
    for family in sorted({r["family"] for r in rows}):
        none = sorted([e for e in output["episodes"] if e["family"] == family and e["method"] == "none"], key=lambda e: e["scenario_id"])
        heur = sorted([e for e in output["episodes"] if e["family"] == family and e["method"] == "heuristic_gate"], key=lambda e: e["scenario_id"])
        assert [e["scenario_id"] for e in none] == [e["scenario_id"] for e in heur]
        d = [h["reported_postfault_loss"] - n["reported_postfault_loss"] for n, h in zip(none, heur)]
        output["paired_heuristic_minus_none"].append({"family": family, "scenario_ids": [e["scenario_id"] for e in none],
            "loss_differences": d, "mean_loss_difference": finite_mean(d),
            "relative_mean_loss_change_percent": 100*finite_mean(d)/finite_mean([e["reported_postfault_loss"] for e in none]),
            "phase_loss_contribution_difference": [{"phase": name,
                "mean_difference": finite_mean([h["phases"][j]["postonset_loss_contribution"]-n["phases"][j]["postonset_loss_contribution"] for n,h in zip(none,heur)])}
                for j,(name,_,_) in enumerate(PHASES)]})
    output["maximum_reconstruction_error"] = max(c["absolute_difference"] for e in output["episodes"] for c in e["checks"].values())
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(analyze(a.results_root), indent=2) + "\n")
