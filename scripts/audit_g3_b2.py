#!/usr/bin/env python3
"""Claude's independent audit of the G3-B2 multi-seed batch (docs/adaptive_execution/G3_B2_MULTISEED_20261129.json),
and of any set of episodes produced by ChatGPT's evaluator (3e76c94 or later).

Reads only config.json / episode_manifest.json / run_status.json / control_trace.jsonl per episode,
plus the walking bench's actuators.json for the leg mask; imports no controller code. Computes the B2
primary (complete, finite, fall-free, contact-free fault window; timeout remains eligible) AND the
walking bench's convention (capped planar loss,
post-termination ticks at the cap) so the two can be compared, plus the gate diagnostics the bench
predicted: gate-reason shares, decision-time packet age, false intervention, adaptation and withdrawal
latency, shadow requests in correction-off arms, and same-seed repeat drift.

  python scripts/audit_g3_b2.py --root <results dir> --plan docs/adaptive_execution/G3_B2_MULTISEED_20261129.json \
      --actuators <actuators.json with leg_mask> --out <audit.json>
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LOSS_CAP = 4.0
WITHDRAWN_RAD = 0.01
HOLD = 10
REASONS = ("apply", "few_samples", "residual", "excitation", "dead_band", "stale")


def rows(path: Path):
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def fmean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def trace_numeric_check(row, joint_count):
    """Check actual samples; declared nonfinite nulls are outcomes, not malformed records."""
    problems = []
    flag = row.get("finite")
    declared = row.get("nonfinite_fields", [])
    if not isinstance(flag, bool) or not isinstance(declared, list):
        return False, ["missing or malformed finite declaration"]
    if bool(declared) == flag:
        problems.append("finite flag contradicts nonfinite_fields")
    fields = {"command": 3, "velocity_body_post_mps": 3, "effective_offset_rad": joint_count}
    for key in ("requested_offset_rad", "bounded_step_offset_rad", "shadow_requested_offset_rad"):
        if key in row:
            fields[key] = joint_count
    actual_finite = True
    for key, size in fields.items():
        values = row.get(key)
        if not isinstance(values, list) or len(values) != size:
            problems.append(f"missing or malformed {key} vector")
            actual_finite = False
            continue
        for index, value in enumerate(values):
            if finite_number(value):
                continue
            actual_finite = False
            # The evaluator serializes a genuine nonfinite measurement as null,
            # with finite=false and its field listed. Other nonnumeric samples
            # or contradictory flags invalidate the evidence, even outside the window.
            if not (flag is False and key in declared and value is None):
                problems.append(f"nonfinite or nonnumeric {key}[{index}] contradicts trace schema")
    return flag is True and actual_finite, problems


def audit_episode(d: Path, leg):
    out = {"episode": d.name, "problems": []}
    try:
        status = json.loads((d / "run_status.json").read_text())
        manifest = json.loads((d / "episode_manifest.json").read_text()) if (d / "episode_manifest.json").is_file() else {}
        tr = rows(d / "control_trace.jsonl")
    except FileNotFoundError as exc:
        out["problems"].append(f"missing {Path(exc.filename).name}")
        return out
    cfg = (json.loads((d / "config.json").read_text()) if (d / "config.json").is_file()
           else manifest.get("args") or manifest.get("config") or {})
    onset = int(cfg.get("fault_onset", status.get("fault_onset_evaluation_only", 200)))
    ret = int(cfg.get("fault_return", status.get("fault_return_evaluation_only", 900)))
    steps = int(cfg.get("steps", 1200))
    adapter = status.get("adapter_method") or cfg.get("adapter")
    gain = float(status.get("fault_gain_evaluation_only", cfg.get("fault_gain", float("nan"))))
    ticks = [int(r["tick"]) for r in tr]
    if ticks != list(range(len(ticks))):
        out["problems"].append("trace ticks are not 0..n-1")
    last = ticks[-1] if ticks else -1
    checked = {}
    for row in tr:
        checked[row["tick"]], issues = trace_numeric_check(row, len(leg))
        out["problems"].extend(f"tick {row['tick']}: {issue}" for issue in issues)
    nonfinite = sum(not checked[r["tick"]] for r in tr)
    def fall_at(row):
        return bool(row.get("fell") or row.get("parent_done"))
    def contact_at(row):
        return bool(row.get("cylinder_contact") or any(row.get("contact_flags", [])))
    fell = any(fall_at(r) for r in tr) or bool(status.get("fell"))
    contact = any(contact_at(r) for r in tr) or int(status.get("physical_contact_ticks", 0)) > 0
    out.update({
        "adapter": adapter, "hidden_gain_evaluation_only": gain, "source_commit": status.get("source_commit"),
        "ticks": len(tr), "last_tick": last, "last_reason": status.get("last_reason"),
        "goal_reached": bool(status.get("goal_reached")), "fell": fell, "cylinder_contact": contact,
        "nonfinite_ticks": nonfinite, "elapsed_wall_s": status.get("elapsed_wall_s"),
        "fault_window": [onset, ret],
        "b2_primary_forward_mse": None, "b2_primary_eligible": False,
    })
    if out["problems"]:
        return out
    if not (0 <= onset < ret <= steps):
        out["problems"].append("invalid fault window or episode horizon")
        return out
    # errors per tick (post-step velocity vs the command applied that tick), bench convention and screen convention
    by = {int(r["tick"]): r for r in tr}
    window = [r for r in tr if onset <= r["tick"] < ret]
    out["fault_window_nonfinite_ticks"] = sum(not checked[r["tick"]] for r in window)
    out["fault_window_fall_ticks"] = sum(fall_at(r) for r in window)
    out["fault_window_contact_ticks"] = sum(contact_at(r) for r in window)
    fwd_err, planar_capped, stop_speed = [], [], []
    for k in range(onset, ret):
        r = by.get(k)
        if r is None:
            planar_capped.append(LOSS_CAP)
            continue
        if not checked[k]:
            continue
        v = r["velocity_body_post_mps"]
        c = r["command"]
        ef, el = float(v[0]) - float(c[0]), float(v[1]) - float(c[1])
        fwd_err.append(ef)
        planar_capped.append(min(ef * ef + el * el, LOSS_CAP))
        if abs(float(c[0])) < 1e-6:
            stop_speed.append(abs(float(v[0])))
    complete_window = all(k in by for k in range(onset, ret))
    failed = fell or contact or nonfinite > 0 or not complete_window
    # Compatibility fields retain the earlier episode-wide outcome filter. The
    # explicit B2 metric below uses only [onset, return); original saved audits
    # are never rewritten. Neither computation requires goal completion.
    out["screen_primary_forward_mse"] = (fmean(e * e for e in fwd_err) if (fwd_err and not failed) else None)
    out["screen_primary_withheld"] = failed
    out["forward_mse_observed_ticks"] = fmean(e * e for e in fwd_err)
    out["bench_capped_planar_loss_window"] = (fmean(planar_capped)
                                             if not out["fault_window_nonfinite_ticks"] else None)
    out["window_coverage"] = len(window) / (ret - onset)
    out["finite_window_coverage"] = len(fwd_err) / (ret - onset)
    eligible = (complete_window and not out["fault_window_nonfinite_ticks"]
                and not out["fault_window_fall_ticks"] and not out["fault_window_contact_ticks"])
    out["b2_primary_eligible"] = eligible and finite_number(out["forward_mse_observed_ticks"])
    out["b2_primary_forward_mse"] = out["forward_mse_observed_ticks"] if out["b2_primary_eligible"] else None
    out["stop_phase_mean_abs_forward_mps"] = fmean(stop_speed)
    # pre-fault and post-return planar error (healthy plant)
    pre = [by[k] for k in range(0, min(onset, last + 1)) if k in by and checked[k]]
    out["prefault_planar_mse"] = fmean(((float(r["velocity_body_post_mps"][0]) - float(r["command"][0])) ** 2
                                        + (float(r["velocity_body_post_mps"][1]) - float(r["command"][1])) ** 2) for r in pre)
    # offsets
    def legmean_abs(vec):
        return fmean(abs(float(x)) for x, m in zip(vec, leg) if m)
    def maxabs(vec):
        return max(abs(float(x)) for x in vec)
    eff = {int(r["tick"]): r["effective_offset_rad"] for r in tr if checked[r["tick"]]}
    healthy_ticks = [k for k in eff if k < onset or k >= ret]
    out["effective_offset_leg_mean_abs_while_healthy_rad"] = fmean(legmean_abs(eff[k]) for k in healthy_ticks)
    out["effective_offset_leg_mean_abs_in_window_rad"] = fmean(legmean_abs(eff[k]) for k in eff if onset <= k < ret)
    out["effective_offset_max_abs_rad"] = max((maxabs(v) for v in eff.values()), default=None)
    out["adaptation_latency_ticks"] = next((k - onset for k in sorted(eff) if k >= onset and maxabs(eff[k]) > WITHDRAWN_RAD), None)
    # withdrawal: first tick >= ret from which max|eff| < 0.01 holds for HOLD ticks
    wd = None
    ks = [k for k in sorted(eff) if k >= ret]
    for i, k in enumerate(ks):
        seg = ks[i:i + HOLD]
        if seg == list(range(k, k + HOLD)) and all(maxabs(eff[j]) < WITHDRAWN_RAD for j in seg):
            wd = k - ret
            break
    out["withdrawal_ticks_after_return"] = wd if ks else None
    # shadow requests (what the gate would have asked for) in correction-off arms
    shadow = [r.get("shadow_requested_offset_rad") for r in tr
              if onset <= int(r["tick"]) < ret and checked[r["tick"]]]
    shadow = [s for s in shadow if s is not None]
    out["shadow_request_leg_mean_abs_in_window_rad"] = fmean(legmean_abs(s) for s in shadow)
    # estimator and gate diagnostics (all arms carry the observer)
    g = {int(r["tick"]): r.get("gain_estimate_post") for r in tr if checked[r["tick"]]}
    out["gain_estimate_leg_mean_at"] = {str(k): (fmean(float(x) for x, m in zip(g[k], leg) if m) if k in g and g[k] is not None else None)
                                        for k in (onset + 20, onset + 60, 600, ret - 1)}
    counts = [0] * 6
    ages = {}
    for r in tr:
        k = int(r["tick"])
        if not (onset <= k < ret) or not checked[k]:
            continue
        gr = r.get("gate_reason_pre")
        if gr is not None:
            for x, m in zip(gr, leg):
                if m and 0 <= int(x) < 6:
                    counts[int(x)] += 1
        ag = r.get("source_age_steps_pre")
        if ag is not None:
            a = max(int(x) for x, m in zip(ag, leg) if m)
            ages[a] = ages.get(a, 0) + 1
    tot = sum(counts) or 1
    out["gate_reason_share_window_leg"] = {n: c / tot for n, c in zip(REASONS, counts)}
    out["decision_age_hist_window_leg_max"] = {str(k): v for k, v in sorted(ages.items())}
    # pre-fall diagnostics for failed arms: gate shares between onset and the end
    if fell:
        out["fall_tick"] = next((int(r["tick"]) for r in tr if r.get("fell")), None)
    out["pose_at"] = {str(k): [float(by[k]["pose_post_xyz"][0]), float(by[k]["pose_post_xyz"][1])]
                      for k in (200, 600, 899) if k in by and checked[k]}
    return out


def paired(rows_a, rows_b, key, n_boot=5000, seed=0):
    import random
    by_a = {r["seed"]: r for r in rows_a if not r.get("problems") and finite_number(r.get(key))}
    by_b = {r["seed"]: r for r in rows_b if not r.get("problems") and finite_number(r.get(key))}
    seeds = sorted(set(by_a) & set(by_b))
    diffs = [by_a[s][key] - by_b[s][key] for s in seeds]
    if not diffs:
        return {"seeds": seeds, "mean": None}
    rnd = random.Random(seed)
    means = sorted(sum(rnd.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"seeds": seeds, "diffs": diffs, "mean": sum(diffs) / len(diffs),
            "ci95": [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]}


def audit_plan_episode(d, leg, arm, plan, manifest=None):
    """A plan comparison requires a real configuration file and valid evidence."""
    try:
        r = audit_episode(d, leg)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        r = {"episode": d.name, "problems": [f"invalid episode evidence: {exc}"]}
    r.update(seed=arm["seed"], cell=arm["cell"])
    try:
        cfg = json.loads((d / "config.json").read_text())
        if not isinstance(cfg, dict):
            raise ValueError("config.json must contain an object")
    except (OSError, ValueError) as exc:
        r["problems"].append(f"missing or invalid config.json: {exc}")
        cfg = {}
    for k, v in (("adapter", arm["adapter"]), ("fault_gain", arm["fault_gain"]), ("seed", arm["seed"]),
                 ("steps", plan["common"]["steps"]), ("fault_onset", plan["common"]["fault_onset"]),
                 ("fault_return", plan["common"]["fault_return"])):
        actual = cfg.get(k)
        same = (finite_number(actual) and abs(actual - v) < 1e-9) if isinstance(v, float) else actual == v
        if not same:
            r["problems"].append(f"config {k}={actual!r} vs plan {v!r}")
    if manifest and manifest.get("source_commit") and r.get("source_commit") != manifest["source_commit"]:
        r["problems"].append("source commit missing or differs from the manifest")
    if r["problems"]:
        r["b2_primary_forward_mse"] = None
        r["b2_primary_eligible"] = False
        r["screen_primary_forward_mse"] = None
        r["screen_primary_withheld"] = True
    r["completed"] = bool(r.get("goal_reached"))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--plan", type=Path, default=Path("docs/adaptive_execution/G3_B2_MULTISEED_20261129.json"))
    ap.add_argument("--actuators", type=Path, required=True, help="JSON with leg_mask (the walking bench writes one)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    leg = json.loads(args.actuators.read_text())["leg_mask"]
    plan = json.loads(args.plan.read_text())
    manifest = json.loads((args.root / "execution_manifest.json").read_text()) if (args.root / "execution_manifest.json").is_file() else None
    results, problems = [], []
    for arm in plan["arms"]:
        d = args.root / arm["directory"]
        if not (d / "control_trace.jsonl").is_file():
            problems.append(f"{arm['id']}: missing (not run or incomplete)")
            continue
        r = audit_plan_episode(d, leg, arm, plan, manifest)
        results.append(r)
        problems += [f"{arm['id']}: {p}" for p in r["problems"]]
    by_cell = {}
    for r in results:
        by_cell.setdefault(r["cell"], []).append(r)
    summary = {}
    for c in [x["cell"] for x in plan["cells"]]:
        rows = by_cell.get(c, [])
        ok = [r for r in rows if not r["problems"]]
        prim = [r["b2_primary_forward_mse"] for r in ok if r["b2_primary_forward_mse"] is not None]
        bench = [r["bench_capped_planar_loss_window"] for r in ok if r["bench_capped_planar_loss_window"] is not None]
        summary[c] = {"episodes": len(ok), "falls": sum(r["fell"] for r in ok), "completed": sum(r["completed"] for r in ok),
                      "contacts": sum(r["cylinder_contact"] for r in ok), "primary_n": len(prim),
                      "primary_mean": (sum(prim) / len(prim)) if prim else None,
                      "bench_loss_mean": (sum(bench) / len(bench)) if bench else None,
                      "false_intervention_leg_rad": fmean(r["effective_offset_leg_mean_abs_while_healthy_rad"] for r in ok
                                                          if r["effective_offset_leg_mean_abs_while_healthy_rad"] is not None),
                      "withdrawal_ticks": [r["withdrawal_ticks_after_return"] for r in ok]}
    pairs = {"moderate_gate - moderate_none": paired(by_cell.get("moderate_gate", []), by_cell.get("moderate_none", []), "b2_primary_forward_mse"),
             "severe_gate - severe_none (bench loss)": paired(by_cell.get("severe_gate", []), by_cell.get("severe_none", []), "bench_capped_planar_loss_window"),
             "severe_inverse - severe_gate": paired(by_cell.get("severe_inverse", []), by_cell.get("severe_gate", []), "b2_primary_forward_mse"),
             "healthy_gate - healthy_none": paired(by_cell.get("healthy_gate", []), by_cell.get("healthy_none", []), "b2_primary_forward_mse")}
    report = {"protocol": plan["protocol_id"], "root": str(args.root), "manifest": manifest,
              "episodes_audited": len(results), "episodes_expected": len(plan["arms"]),
              "primary_eligibility": "Valid evidence and a complete, finite, fall-free, contact-free fault window. "
                                     "Timeout and valid later outcomes do not withhold this window's primary; "
                                     "full-episode outcomes are reported separately.",
              "summary_by_cell": summary, "same_seed_differences": pairs, "problems": problems, "results": results}
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{plan['protocol_id']}: {len(results)}/{len(plan['arms'])} episodes, {len(problems)} problems")
    print(f"{'cell':16s} {'n':>2s} {'falls':>5s} {'done':>4s} {'primary(n)':>12s} {'bench loss':>10s} {'falseInt':>8s} withdrawal")
    for c, sm in summary.items():
        pm = "—" if sm["primary_mean"] is None else f"{sm['primary_mean']:.4f}({sm['primary_n']})"
        bl = "—" if sm["bench_loss_mean"] is None else f"{sm['bench_loss_mean']:.4f}"
        fi = "—" if sm["false_intervention_leg_rad"] is None else f"{sm['false_intervention_leg_rad']:.4f}"
        print(f"{c:16s} {sm['episodes']:2d} {sm['falls']:5d} {sm['completed']:4d} {pm:>12s} {bl:>10s} {fi:>8s} {sm['withdrawal_ticks']}")
    for k, p in pairs.items():
        print(f"  {k}: " + ("no pairs" if p["mean"] is None else f"mean {p['mean']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] seeds {p['seeds']}"))
    for p in problems:
        print("  problem:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
