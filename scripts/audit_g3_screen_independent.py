#!/usr/bin/env python3
"""Claude's independent audit of G3 instrumented-screen episodes (ChatGPT's evaluator at 3e76c94).

Reads only episode_manifest.json / run_status.json / control_trace.jsonl per episode, plus the walking
bench's actuators.json for the leg mask; imports no controller code. Computes the screen's primary
(fault-window forward MSE, withheld on failure) AND the walking bench's convention (capped planar loss,
post-termination ticks at the cap) so the two can be compared, plus the gate diagnostics the bench
predicted: gate-reason shares, decision-time packet age, false intervention, adaptation and withdrawal
latency, shadow requests in correction-off arms, and same-seed repeat drift.

  python scripts/audit_g3_screen_independent.py --root <dir with episode subdirs> \
      --actuators results/bench_dev_cpu_v1_frozen/declared/actuators.json --out <audit.json>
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


def audit_episode(d: Path, leg):
    out = {"episode": d.name, "problems": []}
    try:
        status = json.loads((d / "run_status.json").read_text())
        manifest = json.loads((d / "episode_manifest.json").read_text()) if (d / "episode_manifest.json").is_file() else {}
        tr = rows(d / "control_trace.jsonl")
    except FileNotFoundError as exc:
        out["problems"].append(f"missing {Path(exc.filename).name}")
        return out
    cfg = manifest.get("args") or manifest.get("config") or {}
    onset = int(cfg.get("fault_onset", status.get("fault_onset_evaluation_only", 200)))
    ret = int(cfg.get("fault_return", status.get("fault_return_evaluation_only", 900)))
    steps = int(cfg.get("steps", 1200))
    adapter = status.get("adapter_method") or cfg.get("adapter")
    gain = float(status.get("fault_gain_evaluation_only", cfg.get("fault_gain", float("nan"))))
    ticks = [int(r["tick"]) for r in tr]
    if ticks != list(range(len(ticks))):
        out["problems"].append("trace ticks are not 0..n-1")
    last = ticks[-1] if ticks else -1
    nonfinite = sum(1 for r in tr if not r.get("finite", True))
    fell = any(bool(r.get("fell")) for r in tr) or bool(status.get("fell"))
    contact = any(bool(r.get("cylinder_contact")) for r in tr) or int(status.get("physical_contact_ticks", 0)) > 0
    out.update({
        "adapter": adapter, "hidden_gain_evaluation_only": gain, "source_commit": status.get("source_commit"),
        "ticks": len(tr), "last_tick": last, "last_reason": status.get("last_reason"),
        "goal_reached": bool(status.get("goal_reached")), "fell": fell, "cylinder_contact": contact,
        "nonfinite_ticks": nonfinite, "elapsed_wall_s": status.get("elapsed_wall_s"),
        "fault_window": [onset, ret],
    })
    # errors per tick (post-step velocity vs the command applied that tick), bench convention and screen convention
    by = {int(r["tick"]): r for r in tr}
    fwd_err, planar_capped, stop_speed = [], [], []
    for k in range(onset, ret):
        r = by.get(k)
        if r is None:
            planar_capped.append(LOSS_CAP)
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
    out["screen_primary_forward_mse"] = (fmean(e * e for e in fwd_err) if (fwd_err and not failed) else None)
    out["screen_primary_withheld"] = failed
    out["forward_mse_observed_ticks"] = fmean(e * e for e in fwd_err)
    out["bench_capped_planar_loss_window"] = fmean(planar_capped)
    out["window_coverage"] = len(fwd_err) / (ret - onset)
    out["stop_phase_mean_abs_forward_mps"] = fmean(stop_speed)
    # pre-fault and post-return planar error (healthy plant)
    pre = [by[k] for k in range(0, min(onset, last + 1)) if k in by]
    out["prefault_planar_mse"] = fmean(((float(r["velocity_body_post_mps"][0]) - float(r["command"][0])) ** 2
                                        + (float(r["velocity_body_post_mps"][1]) - float(r["command"][1])) ** 2) for r in pre)
    # offsets
    def legmean_abs(vec):
        return fmean(abs(float(x)) for x, m in zip(vec, leg) if m)
    def maxabs(vec):
        return max(abs(float(x)) for x in vec)
    eff = {int(r["tick"]): r["effective_offset_rad"] for r in tr}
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
        if len(seg) == HOLD and all(maxabs(eff[j]) < WITHDRAWN_RAD for j in seg):
            wd = k - ret
            break
    out["withdrawal_ticks_after_return"] = wd if ks else None
    # shadow requests (what the gate would have asked for) in correction-off arms
    shadow = [r.get("shadow_requested_offset_rad") for r in tr if onset <= int(r["tick"]) < ret]
    shadow = [s for s in shadow if s is not None]
    out["shadow_request_leg_mean_abs_in_window_rad"] = fmean(legmean_abs(s) for s in shadow)
    # estimator and gate diagnostics (all arms carry the observer)
    g = {int(r["tick"]): r.get("gain_estimate_post") for r in tr}
    out["gain_estimate_leg_mean_at"] = {str(k): (fmean(float(x) for x, m in zip(g[k], leg) if m) if k in g and g[k] is not None else None)
                                        for k in (onset + 20, onset + 60, 600, ret - 1)}
    counts = [0] * 6
    ages = {}
    for r in tr:
        k = int(r["tick"])
        if not (onset <= k < ret):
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
    out["pose_at"] = {str(k): [float(by[k]["pose_post_xyz"][0]), float(by[k]["pose_post_xyz"][1])] for k in (200, 600, 899) if k in by}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--actuators", type=Path, default=Path("results/bench_dev_cpu_v1_frozen/declared/actuators.json"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    leg = json.loads(args.actuators.read_text())["leg_mask"]
    episodes = sorted(p for p in args.root.iterdir() if p.is_dir() and (p / "control_trace.jsonl").is_file())
    results = [audit_episode(p, leg) for p in episodes]
    # same-seed repeat drift
    drift = {}
    byname = {r["episode"]: r for r in results}
    for a, b in (("healthy_none", "healthy_none_repeat"), ("moderate_none", "moderate_none_repeat")):
        if a in byname and b in byname:
            pa, pb = byname[a].get("pose_at", {}), byname[b].get("pose_at", {})
            drift[f"{a} vs {b}"] = {k: math.dist(pa[k], pb[k]) for k in pa if k in pb}
    report = {"root": str(args.root), "episodes_audited": len(results), "results": results, "same_seed_repeat_drift_m": drift}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    # compact table
    print(f"{'episode':22s} {'adapter':17s} {'gain':>5s} {'ticks':>5s} {'reason':22s} {'fell':>4s} {'fwdMSE':>8s} {'benchLoss':>9s} {'stop|v|':>7s} {'offHealthy':>10s} {'adaptLat':>8s} {'wd':>5s} {'wall_s':>6s}")
    for r in results:
        if r["problems"]:
            print(r["episode"], r["problems"]); continue
        f = lambda v, w=8, p=4: ("—" if v is None else f"{v:{w}.{p}f}")
        print(f"{r['episode']:22s} {str(r['adapter']):17s} {r['hidden_gain_evaluation_only']:5.2f} {r['ticks']:5d} {str(r['last_reason'])[:22]:22s} "
              f"{int(r['fell']):4d} {f(r['screen_primary_forward_mse'])} {f(r['bench_capped_planar_loss_window'],9)} {f(r['stop_phase_mean_abs_forward_mps'],7,3)} "
              f"{f(r['effective_offset_leg_mean_abs_while_healthy_rad'],10)} {str(r['adaptation_latency_ticks']):>8s} {str(r['withdrawal_ticks_after_return']):>5s} {f(r['elapsed_wall_s'],6,0)}")
    if drift:
        print("same-seed repeat drift (m):", json.dumps(drift))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
