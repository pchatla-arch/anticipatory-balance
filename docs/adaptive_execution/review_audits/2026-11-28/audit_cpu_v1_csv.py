#!/usr/bin/env python3
"""Audit 864 frozen CPU development rows/108 summary cells; never runs physics.

Requires NumPy. Result commit be29666cd6d66323c5e667dff8261b33343f063b.
Optional severe-gain NPZ traces add a descriptive gate-reason diagnostic.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXPECTED_CSV_BLOBS = {
    "declared": "a5f06b30fd10775e2a73b1d2f00281f06710e6db",
    "declared_fast": "2f62af05dc93f5743017610ef415f9227a0bc58b",
    "exact": "e14a2ea74e9f8fb8d51a58e0bafd2d8972d3d24b",
}


def fingerprint(path):
    b = path.read_bytes()
    return {"sha256": hashlib.sha256(b).hexdigest(),
        "git_blob_sha1": hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()}


def analyze(root):
    out = {"analysis": "Independent CPU CSV recomputation; no new physics", "result_commit": "be29666cd6d66323c5e667dff8261b33343f063b",
        "rows": 0, "cell_count": 0, "max_mean_absolute_mismatch": 0.0,
        "caveats": [
            "These 864 records reuse 72 family/scenario keys across four methods and three telemetry presets; they are not 864 independent scenario draws.",
            "300-tick CPU development screen; do not pool with 400-tick GPU S1a.",
            "Per-preset configs record d756c37 for declared and aec7f18 for exact/declared_fast; API comparison confirms the only source difference is scripts/make_oaa_figures.py.",
            "The stale_telemetry family overrides packet latency to 5–10 ticks for every preset; declared and declared_fast stale traces are identical blobs.",
            "harmful_offset_rad measures unnecessary intervention magnitude, not a damage or fall event.",
            "reason fractions describe the saved controller decisions; they do not establish causality for the failures without ablations.",
        ], "inputs": {}, "cells": [], "paired_heuristic_minus_inverse": [], "severe_trace_diagnostics": []}
    all_ids = set()
    for tele in ("exact", "declared_fast", "declared"):
        p = root / tele
        fp = fingerprint(p / "episodes.csv")
        assert fp["git_blob_sha1"] == EXPECTED_CSV_BLOBS[tele]
        config = json.loads((p / "config.json").read_text())
        sums = json.loads((p / "summary.json").read_text())
        rows = list(csv.DictReader((p / "episodes.csv").open(newline="")))
        assert len(rows) == 288
        assert all(r["nonfinite"] == "False" and r["pre_fault_failed"] == "False" for r in rows)
        all_ids.update(r["scenario_id"] for r in rows)
        groups = defaultdict(list)
        for r in rows:
            assert r["telemetry"] == tele
            groups[(r["family"], r["method"])].append(r)
        assert len(groups) == 36 and all(len(v) == 8 for v in groups.values())
        out["inputs"][tele] = {"csv_fingerprint": fp, "config_fingerprint": fingerprint(p / "config.json"),
            "source_commit": config["source_commit"], "steps": config["steps"], "devices": config["devices"],
            "telemetry": config["telemetry"][tele], "rls": config["rls"], "heuristic": config["heuristic"]}
        for (family, method), group in sorted(groups.items()):
            group.sort(key=lambda r: r["scenario_id"])
            summary = sums["cells"][f"{family}|{tele}|{method}"]
            cell = {"family": family, "telemetry": tele, "method": method, "n": len(group),
                "scenario_ids": [r["scenario_id"] for r in group], "falls": sum(r["fell"] == "True" for r in group),
                "withdrawal_steps": [int(r["withdrawal_steps"]) for r in group]}
            for k in ("postfault_loss", "progress_m", "harmful_offset_rad", "mean_applied_offset_rad", "gain_abs_error"):
                value = float(np.mean([float(r[k]) for r in group]))
                name = k if k.startswith("mean_") else "mean_" + k
                cell[name] = value
                mismatch = abs(value - summary[name])
                out["max_mean_absolute_mismatch"] = max(out["max_mean_absolute_mismatch"], mismatch)
                assert mismatch < 1e-12
            assert cell["falls"] / 8 == summary["fall_rate"] and summary["invalid_episodes"] == 0
            out["cells"].append(cell)
        for family in sorted({r["family"] for r in rows}):
            ids = [[r["scenario_id"] for r in groups[(family,m)]] for m in ("none","oracle","estimated_inverse","heuristic_gate")]
            assert all(x == ids[0] for x in ids)
            inv = groups[(family,"estimated_inverse")]
            heur = groups[(family,"heuristic_gate")]
            diffs = [float(h["postfault_loss"])-float(i["postfault_loss"]) for h,i in zip(heur,inv)]
            out["paired_heuristic_minus_inverse"].append({"family": family, "telemetry": tele,
                "mean_loss_difference": float(np.mean(diffs)), "loss_differences": diffs,
                "heuristic_falls_inverse_survives": sum(h["fell"]=="True" and i["fell"]=="False" for h,i in zip(heur,inv)),
                "inverse_falls_heuristic_survives": sum(i["fell"]=="True" and h["fell"]=="False" for h,i in zip(heur,inv))})
        trace = p / f"trace_gain_055_{tele}_heuristic_gate.npz"
        if trace.exists():
            with np.load(trace, allow_pickle=False) as data:
                leg = np.asarray(json.loads((p / "actuators.json").read_text())["leg_mask"], dtype=bool)
                rowgroup = groups[("gain_055","heuristic_gate")]
                cases=[]
                for i,row in enumerate(rowgroup):
                    onset=int(data["onset"][i]); reason=data["reason"][onset:onset+20,i][:,leg]
                    alive=data["alive"][onset:onset+20,i]; reason=reason[alive].reshape(-1)
                    count=np.bincount(reason, minlength=6)
                    cases.append({"scenario_id": row["scenario_id"], "onset": onset,
                        "fell": row["fell"]=="True", "termination_step": int(row["termination_step"]),
                        "first20_observed_leg_decision_count":len(reason),
                        "reason_counts":dict(zip(("apply","few_samples","residual","excitation","dead_band","stale"),map(int,count)))})
                out["severe_trace_diagnostics"].append({"telemetry":tele,"trace_fingerprint":fingerprint(trace),"cases":cases})
        out["rows"]+=len(rows);out["cell_count"]+=len(groups)
    out["unique_family_scenario_keys"]=len(all_ids)
    assert out["rows"]==864 and out["cell_count"]==108 and len(all_ids)==72
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); a.output.write_text(json.dumps(analyze(a.results_root),indent=2)+"\n")
