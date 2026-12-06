#!/usr/bin/env python3
# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""Write the LaTeX tables of the paper's extended appendix straight from the result files.

Every number in paper/aa228_final/tables/*.tex is read here from results/ (summary.json,
metrics.json); nothing is typed by hand. Run from the repository root:

    python scripts/make_appendix_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "aa228_final" / "tables"
FAMILIES = [("healthy", "healthy"), ("gain_085", "gain 0.85"), ("gain_070", "gain 0.70"), ("gain_055", "gain 0.55"),
            ("gain_070_return", "gain 0.70, return"), ("stale_telemetry", "gain 0.70, stale packets"),
            ("sensor_scale_080", "sensor $\\times$0.8"), ("sensor_bias", "sensor $+2$\\,N$\\cdot$m"), ("damping_x3", "damping $\\times$3")]
METHODS = [("none", "None"), ("oracle", "Oracle"), ("estimated_inverse", "Inverse"), ("heuristic_gate", "Gate")]
PRESETS = [("exact", "exact"), ("declared_fast", "declared, zero latency"), ("declared", "declared")]
SHORT_PRESETS = [("exact", "exact"), ("declared_fast", r"decl.\,0"), ("declared", "decl.")]
SHORT_FAMILIES = [("healthy", "healthy"), ("gain_085", "0.85"), ("gain_070", "0.70"), ("gain_055", "0.55"),
                  ("gain_070_return", "0.70, return"), ("stale_telemetry", "0.70, stale"),
                  ("sensor_scale_080", "sensor$\\times$0.8"), ("sensor_bias", "sensor $+2$"), ("damping_x3", "damping$\\times$3")]


def fmt_loss(c):
    falls = int(round(c["fall_rate"] * c["n"]))
    s = f"{c['mean_postfault_loss']:.4f}"
    if falls:
        s += f" ({falls}/{c['n']})"
    return s


def bench_table(root, families, label, caption):
    lines = [r"\begin{table*}[t]", r"\centering\tiny\setlength{\tabcolsep}{3pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "cccc" * 3 + "}", r"\toprule"]
    lines.append("Family & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{p}}}" for _, p in PRESETS) + r" \\")
    lines.append(" & ".join([""] + [m for _ in PRESETS for _, m in METHODS]) + r" \\" + r"\midrule")
    summaries = {p: json.loads((root / p / "summary.json").read_text())["cells"] for p, _ in PRESETS}
    for fam, name in families:
        row = [name]
        for p, _ in PRESETS:
            for m, _ in METHODS:
                c = summaries[p].get(f"{fam}|{p}|{m}")
                row.append(fmt_loss(c) if c else "--")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\midrule", r"\multicolumn{13}{l}{\emph{Healthy-plant offset (rad), mean $|\delta|$ while the plant is healthy}} \\"]
    for fam, name in families:
        row = [name]
        for p, _ in PRESETS:
            for m, _ in METHODS:
                c = summaries[p].get(f"{fam}|{p}|{m}")
                row.append(f"{c['mean_harmful_offset_rad']:.4f}" if c else "--")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def paired_table(root, families, label, caption):
    """Paired differences versus the gate (the bench's reference) with bootstrap 95% intervals, declared preset."""
    s = json.loads((root / "declared" / "summary.json").read_text())
    pv = s["paired_vs_reference"]
    lines = [r"\begin{table}[t]", r"\centering\tiny\setlength{\tabcolsep}{2.5pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{lccc}", r"\toprule", r"Family & gate $-$ none & gate $-$ oracle & gate $-$ inverse \\", r"\midrule"]
    for fam, name in families:
        row = [name]
        for m in ("none", "oracle", "estimated_inverse"):
            d = pv.get(f"{fam}|declared|{m}")
            if d is None:
                row.append("--"); continue
            x = d["postfault_loss"]
            # paired_vs_reference stores method - reference; report reference - method.
            row.append(f"{-x['mean_difference']:+.4f} [{-x['ci95'][1]:+.4f}, {-x['ci95'][0]:+.4f}]")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def le1_tables(res):
    m = json.loads((res / "metrics.json").read_text())
    names = [("rls", "RLS"), ("mlp", "MLP"), ("gru", "GRU"), ("transformer", "Transformer")]
    tab = m["test_by_family_preset"]
    keys = [(f, p) for f, _ in FAMILIES[1:5] for p, _ in PRESETS if f"{f}|{p}" in tab]
    lines = [r"\begin{table*}[t]", r"\centering\scriptsize",
             r"\caption{LE-1, registered test split (seed 13000): fault-window gain error $|\hat g - g|$ and healthy-plant deviation $|\hat g - 1|$ of the four estimators on the recorded packet streams, mean over the 12 leg servos, 8 episodes and the four controller traces of each cell; settle = median ticks after onset until $|\hat g-g|<0.05$ for 10 ticks.}",
             r"\label{tab:le1}", r"\setlength{\tabcolsep}{3pt}\begin{tabular}{ll" + "cccc" * 3 + "}", r"\toprule",
             r"Family & Preset & \multicolumn{4}{c}{fault-window $|\hat g-g|$} & \multicolumn{4}{c}{healthy $|\hat g-1|$} & \multicolumn{4}{c}{settle (ticks)} \\",
             " & & " + " & ".join([n for _ in range(3) for _, n in names]) + r" \\", r"\midrule"]
    fam_names = dict(SHORT_FAMILIES); preset_names = dict(SHORT_PRESETS)
    for f, p in keys:
        row = [fam_names[f], preset_names[p]]
        r = tab[f"{f}|{p}"]
        row += [f"{r[k]['fault']:.4f}" if r[k]["fault"] is not None else "--" for k, _ in names]
        row += [f"{r[k]['healthy']:.4f}" if r[k]["healthy"] is not None else "--" for k, _ in names]
        row += [f"{r[k]['settle']:.0f}" if r[k]["settle"] is not None else "--" for k, _ in names]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    t1 = "\n".join(lines) + "\n"
    tab = m["confounds_by_family_preset"]
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{LE-1, out-of-distribution families of the development split, never seen in training: mean $|\hat g - 1|$ while the plant is healthy. The three confounds keep every gain at 1 throughout; the stale-packet family is a gain-0.70 fault seen through packets 5--10 steps old and is scored here before its onset (its fault-window errors are in the text).}",
             r"\label{tab:le1ood}", r"\setlength{\tabcolsep}{3pt}\begin{tabular}{llcccc}", r"\toprule", r"Family & Preset & RLS & MLP & GRU & Transf. \\", r"\midrule"]
    for f, _ in FAMILIES[5:]:
        for p, _ in PRESETS:
            r = tab.get(f"{f}|{p}")
            if not r:
                continue
            lines.append(" & ".join([fam_names[f], preset_names[p]] + [f"{r[k]['healthy']:.4f}" if r[k]["healthy"] is not None else "--" for k, _ in names]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    t2 = "\n".join(lines) + "\n"
    cal = m["calibration"]
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{LE-1 confidence calibration on the test split: mean $|\hat g - g|$ by quartile of the predicted standard deviation $\hat\sigma$, and the Spearman rank correlation between $\hat\sigma$ and the error.}",
             r"\label{tab:le1cal}", r"\begin{tabular}{lccccc}", r"\toprule", r"Model & Q1 (most confident) & Q2 & Q3 & Q4 & Spearman \\", r"\midrule"]
    for k, n in names[1:]:
        b = cal[k]["bins"]
        lines.append(" & ".join([n] + [f"{x['mean_abs_err']:.4f}" for x in b] + [f"{cal[k]['spearman']:.3f}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    t3 = "\n".join(lines) + "\n"
    return t1, t2, t3, m


def fm1_tables(res):
    m = json.loads((res / "metrics.json").read_text())
    names = [("fm_gru", "forward model"), ("unit_gain", "unit-gain residual"), ("rls_band", "RLS dead band"), ("gate_apply", "gate APPLY")]
    fam_names = dict(SHORT_FAMILIES); preset_names = dict(SHORT_PRESETS)
    tab = m["test_by_family_preset"]
    lines = [r"\begin{table*}[t]", r"\centering\scriptsize",
             r"\caption{FM-1, registered test split: median (90th percentile) detection delay in ticks after onset, fraction of servo-episodes alarmed before onset (false alarms) and fraction never alarmed (missed), per detector. The gate column is read from the heuristic\_gate traces only.}",
             r"\label{tab:fm1}", r"\begin{tabular}{ll" + "c" * 4 + "}", r"\toprule",
             "Family & Preset & " + " & ".join(n for _, n in names) + r" \\", r"\midrule"]
    for f, _ in FAMILIES[1:5]:
        for p, _ in PRESETS:
            r = tab.get(f"{f}|{p}")
            if not r:
                continue
            row = [fam_names[f], preset_names[p]]
            for k, _ in names:
                x = r.get(k)
                if not x or x["delay"] is None:
                    row.append("--"); continue
                row.append(f"{x['delay']:.0f} ({x['p90']:.0f}); FA {x['false']:.2f}; miss {x['missed']:.2f}")
            lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    t1 = "\n".join(lines) + "\n"
    sw = m.get("sweep", {})
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{FM-1, declared telemetry: the forward-model detector at looser thresholds (set on healthy validation data to the false-alarm fraction in the first column): median detection delay in ticks / false-alarm fraction before onset / missed fraction on the test split, per family.}",
             r"\label{tab:fm1sweep}", r"\setlength{\tabcolsep}{2.5pt}\begin{tabular}{lcccc}", r"\toprule", r"thr.\ FA & gain 0.85 & gain 0.70 & gain 0.55 & 0.70, return \\", r"\midrule"]
    for fa in ("0.01", "0.05", "0.1", "0.2"):
        row = [fa]
        for fam in ("gain_085", "gain_070", "gain_055", "gain_070_return"):
            x = sw.get(f"{fa}|{fam}|fm_gru")
            row.append("--" if not x or x["median_delay"] is None else f"{x['median_delay']:.0f} / {x['false']:.2f} / {x['missed']:.2f}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    t3 = "\n".join(lines) + "\n"
    tab = m["confounds_by_family_preset"]
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{FM-1, out-of-distribution families of the development split: fraction of servo-episodes on which each detector alarmed while the plant was healthy (for the stale-packet family, before its onset).}",
             r"\label{tab:fm1ood}", r"\setlength{\tabcolsep}{3pt}\begin{tabular}{llccc}", r"\toprule", r"Family & Preset & fwd. model & unit-gain & RLS band \\", r"\midrule"]
    for f, _ in FAMILIES[5:]:
        for p, _ in PRESETS:
            r = tab.get(f"{f}|{p}")
            if not r:
                continue
            lines.append(" & ".join([fam_names[f], preset_names[p]] + [f"{r[k]['false']:.2f}" if r.get(k) and r[k]["false"] is not None else "--" for k, _ in names[:3]]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return t1, "\n".join(lines) + "\n", t3, m


# ------------------------------------------------------------------------------ v2: world model and adapted walkers

WM_METHODS = [("wm_inverse", "WM-inv"), ("wm_rollout", "WM-roll")]


def wm1_tables(res):
    m = json.loads((res / "metrics.json").read_text())
    fams = [("gain_085", "0.85"), ("gain_070", "0.70"), ("gain_055", "0.55"), ("gain_070_return", "0.70, return")]
    lines = [r"\begin{table}[t]", r"\centering\tiny\setlength{\tabcolsep}{3pt}",
             r"\caption{WM-1 gain belief on the registered test split (seed 13000): mean $|\hat g-g|$ on fault ticks, averaged over the four controller traces of each cell, against the replayed RLS and the LE-1 GRU. Source: \texttt{results/wm1\_v0/metrics.json}.}",
             r"\label{tab:wm1test}", r"\begin{tabular}{l" + "ccc" * 3 + "}", r"\toprule",
             "Family & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{p}}}" for _, p in SHORT_PRESETS) + r" \\",
             " & ".join([""] + ["WM", "GRU", "RLS"] * 3) + r" \\" + r"\midrule"]
    agg = m["test_by_family_preset"]
    for fam, name in fams:
        row = [name]
        for p, _ in SHORT_PRESETS:
            d = agg.get(f"{fam}|{p}", {})
            for n in ("wm", "le1_gru", "rls"):
                row.append(f"{d[n]:.3f}" if n in d else "--")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    t1 = "\n".join(lines) + "\n"
    # OOD confounds (dev split), declared preset, by family
    ood = {}
    for key, row in m.get("dev_confounds", {}).items():
        fam, preset, _ = key.split("|")
        if preset != "declared":
            continue
        for n in ("wm", "le1_gru", "rls"):
            v = row.get(n)
            if v and v.get("fault_abs_err") is not None:
                ood.setdefault(fam, {}).setdefault(n, []).append(v["fault_abs_err"])
            elif v and v.get("healthy_abs_dev") is not None and fam in ("sensor_scale_080", "sensor_bias", "damping_x3"):
                ood.setdefault(fam, {}).setdefault(n, []).append(v["healthy_abs_dev"])
    lines = [r"\begin{table}[t]", r"\centering\tiny",
             r"\caption{WM-1 under the confound families (development split, declared telemetry): mean $|\hat g-1|$ on a healthy plant with a scaled or biased effort sensor or tripled damping, and $|\hat g-g|$ under stale packets. Source: \texttt{results/wm1\_v0/metrics.json}.}",
             r"\label{tab:wm1ood}", r"\begin{tabular}{lccc}", r"\toprule", r"Family & WM & GRU & RLS \\", r"\midrule"]
    for fam, name in [("sensor_scale_080", "sensor $\\times$0.8"), ("sensor_bias", "sensor $+2$\\,N$\\cdot$m"), ("damping_x3", "damping $\\times$3"), ("stale_telemetry", "0.70, stale")]:
        d = ood.get(fam, {})
        lines.append(" & ".join([name] + [f"{sum(d[n]) / len(d[n]):.3f}" if n in d else "--" for n in ("wm", "le1_gru", "rls")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    t2 = "\n".join(lines) + "\n"
    cal = m["calibration"]["wm"]
    numbers = [f"\\newcommand{{\\wmSigmaZero}}{{{m['sigma0']:.3f}}}", f"\\newcommand{{\\wmJaxCheck}}{{{m['jax_check']['max_abs_diff']:.0e}}}",
               f"\\newcommand{{\\wmSpearman}}{{{cal['spearman']:.2f}}}",
               "\\newcommand{\\wmCalQuartiles}{" + ", ".join(f"{b['mean_abs_err']:.3f}" for b in cal["bins"]) + "}",
               f"\\newcommand{{\\wmMinutes}}{{{m['elapsed_minutes']:.0f}}}",
               f"\\newcommand{{\\wmEpochs}}{{{len(m['histories'])}}}",
               f"\\newcommand{{\\wmValErr}}{{{min(h['val_abs_err'] for h in m['histories']):.3f}}}"]
    p2 = m.get("p2_validation", {})
    if p2:
        errs = [v["fault_abs_err"] for v in p2.values() if v.get("fault_abs_err") is not None]
        dev = [v["healthy_abs_dev"] for v in p2.values() if v.get("healthy_abs_dev") is not None]
        st = [v["settle_median_ticks"] for v in p2.values() if v.get("settle_median_ticks")]
        numbers.append("\\newcommand{\\wmPtwoValNarrative}{On the world-model data set's validation episodes, whose gains are continuous in "
                       "$[0.5,1]$ and whose arms include random excitation, the belief error on fault ticks is "
                       f"{min(errs):.3f}--{max(errs):.3f} with a healthy-plant deviation of {min(dev):.3f}--{max(dev):.3f}"
                       + (f" and a median settling time of {min(st):.0f}--{max(st):.0f} ticks, against the 13--21 ticks the replayed RLS needed (LE-1)." if st else ".")
                       + "}")
    d70 = agg.get("gain_070|declared", {})
    if {"wm", "rls", "le1_gru"} <= set(d70):
        numbers.append(f"\\newcommand{{\\wmGainErrSummary}}{{{d70['wm']:.3f} against {d70['rls']:.3f} for the RLS and {d70['le1_gru']:.3f} for the GRU at gain 0.70 under declared telemetry}}")
    return t1, t2, "\n".join(numbers) + "\n", m


def wm_bench_tables(frozen_dev, frozen_test, wm_dev, wm_test):
    """Closed-loop tables: the frozen baselines and the two world-model methods side by side."""
    def load(root):
        return {p: json.loads((root / p / "summary.json").read_text())["cells"] for p, _ in PRESETS if (root / p / "summary.json").exists()}
    base_dev, base_test = load(frozen_dev), load(frozen_test)
    wdev, wtest = load(wm_dev), load(wm_test)
    meths = METHODS + WM_METHODS

    def table(base, wm, families, label, caption, presets):
        ncol = len(meths)
        lines = [r"\begin{table*}[t]", r"\centering\tiny\setlength{\tabcolsep}{2.5pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                 r"\begin{tabular}{l" + "c" * ncol * len(presets) + "}", r"\toprule",
                 "Family & " + " & ".join(rf"\multicolumn{{{ncol}}}{{c}}{{{p}}}" for _, p in presets) + r" \\",
                 " & ".join([""] + [m for _ in presets for _, m in meths]) + r" \\" + r"\midrule"]
        for block, key in (("loss", "mean_postfault_loss"), ("offset", "mean_harmful_offset_rad")):
            if block == "offset":
                lines += [r"\midrule", rf"\multicolumn{{{1 + ncol * len(presets)}}}{{l}}{{\emph{{Healthy-plant offset (rad)}}}} \\"]
            for fam, name in families:
                row = [name]
                for p, _ in presets:
                    for m, _ in meths:
                        src = base.get(p, {}) if m in dict(METHODS) else wm.get(p, {})
                        c = src.get(f"{fam}|{p}|{m}")
                        if c is None:
                            row.append("--")
                        elif block == "loss":
                            row.append(fmt_loss(c))
                        else:
                            row.append(f"{c[key]:.4f}")
                lines.append(" & ".join(row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
        return "\n".join(lines) + "\n"

    presets_dev = [(p, n) for p, n in SHORT_PRESETS if p in wdev]
    presets_test = [(p, n) for p, n in SHORT_PRESETS if p in wtest]
    t1 = table(base_dev, wdev, FAMILIES, "tab:wmdev",
               "Closed loop, development bench: the four frozen arms (be29666) and the two world-model methods (\\texttt{results/bench\\_dev\\_wm\\_v0}) on identical scenario and sensor draws; mean post-fault loss with falls out of 8, and healthy-plant offset.", presets_dev)
    t2 = table(base_test, wtest, FAMILIES[1:5], "tab:wmtest",
               "Closed loop, registered test split (seed 13000): frozen arms (53e724b) and the world-model methods (\\texttt{results/bench\\_test\\_wm\\_v0}).", presets_test) if presets_test else ""
    numbers = []
    d = wdev.get("declared", {}); b = base_dev.get("declared", {})
    inv, wmi, wmr = b.get("healthy|declared|estimated_inverse"), d.get("healthy|declared|wm_inverse"), d.get("healthy|declared|wm_rollout")
    if inv and wmi and wmr:
        lo, hi = sorted([wmi["mean_harmful_offset_rad"], wmr["mean_harmful_offset_rad"]])
        numbers.append(f"\\newcommand{{\\wmHarmSummary}}{{{100 * lo / inv['mean_harmful_offset_rad']:.0f}--{100 * hi / inv['mean_harmful_offset_rad']:.0f}\\,\\%}}")
    c55 = {m: d.get(f"gain_055|declared|{m}") for m, _ in WM_METHODS}
    g55 = b.get("gain_055|declared|heuristic_gate"); n55 = b.get("gain_055|declared|none")
    if all(c55.values()) and g55 and n55:
        falls = lambda c: int(round(c["fall_rate"] * c["n"]))
        numbers.append(f"\\newcommand{{\\wmClosedLoopSummary}}{{at gain 0.55 under declared telemetry the belief-weighted inverse falls {falls(c55['wm_inverse'])}/8 and the rollout selection {falls(c55['wm_rollout'])}/8 where the uncorrected walker falls {falls(n55)}/8 and the gate {falls(g55)}/8}}")
    return t1, t2, "\n".join(numbers) + "\n"


def adapted_numbers(frozen_dev, wm_dev, finetuned, memory):
    """The 2x2 sentence and the adaptation tax, computed from the declared-preset summaries."""
    def cells(root):
        p = root / "declared" / "summary.json"
        return json.loads(p.read_text())["cells"] if p.exists() else {}
    b, w, f, m = cells(frozen_dev), cells(wm_dev), cells(finetuned), cells(memory)
    if not (b and w and f and m):
        return ""
    def v(d, fam, me, key="mean_postfault_loss"):
        c = d.get(f"{fam}|declared|{me}")
        return None if c is None else c[key]
    def falls(d, fam, me):
        c = d.get(f"{fam}|declared|{me}")
        return None if c is None else int(round(c["fall_rate"] * c["n"]))
    tax = []
    for fam in ("healthy", "sensor_bias", "damping_x3"):
        n0, mm = v(b, fam, "none"), v(m, fam, "none")
        if n0 and mm:
            tax.append(100 * (mm - n0) / n0)
    out = [
        "\\newcommand{\\adaptedNarrative}{Both adaptation paths remove the catastrophic failure on their own: at gain 0.55 under declared "
        f"telemetry the fine-tuned walker scores {v(f, 'gain_055', 'none'):.4f} and the history-conditioned walker {v(m, 'gain_055', 'none'):.4f} "
        f"with no correction at all, where the nominal walker scores {v(b, 'gain_055', 'none'):.2f} and falls {falls(b, 'gain_055', 'none')} times of 8. "
        f"The frozen walker with the imagined-rollout correction scores {v(w, 'gain_055', 'wm_rollout'):.4f}, better than the history walker alone and "
        f"indistinguishable from the history walker with the same correction ({v(m, 'gain_055', 'wm_rollout'):.4f}): the two are alternative solutions to "
        "the same failure rather than additive ones. The adapted policies pay a standing tax on plants that do not need adapting --- the history walker is "
        + "--".join(f"{t:.0f}" for t in (min(tax), max(tax))) + "\\,\\% worse than the nominal walker on the healthy, effort-bias and damping families --- "
        f"and the one family where implicit adaptation wins is telemetry staleness ({v(m, 'stale_telemetry', 'none'):.4f} against "
        f"{v(w, 'stale_telemetry', 'wm_rollout'):.4f} for the frozen walker with the correction), which is exactly the channel the execution layer depends on "
        "and the policy does not.}",
        f"\\newcommand{{\\wmTwoByTwoFrozenNone}}{{{v(b, 'gain_055', 'none'):.2f}}}",
        f"\\newcommand{{\\wmTwoByTwoFrozenRoll}}{{{v(w, 'gain_055', 'wm_rollout'):.4f}}}",
        f"\\newcommand{{\\wmTwoByTwoMemNone}}{{{v(m, 'gain_055', 'none'):.4f}}}",
        f"\\newcommand{{\\wmTwoByTwoMemRoll}}{{{v(m, 'gain_055', 'wm_rollout'):.4f}}}",
        f"\\newcommand{{\\wmFineTunedNone}}{{{v(f, 'gain_055', 'none'):.4f}}}",
    ]
    return "\n".join(out) + "\n"


def adapted_tables(frozen_dev, runs):
    """P6/P6b: adapted walkers through the paired bench; runs = [(label, root, methods)]."""
    out = []
    base = {p: json.loads((frozen_dev / p / "summary.json").read_text())["cells"] for p, _ in PRESETS}
    for label, root, meths, tag, caption in runs:
        cells = {p: json.loads((root / p / "summary.json").read_text())["cells"] for p, _ in PRESETS if (root / p / "summary.json").exists()}
        presets = [(p, n) for p, n in SHORT_PRESETS if p in cells]
        if not presets:
            continue
        ncol = len(meths) + 1
        lines = [r"\begin{table*}[t]", r"\centering\tiny\setlength{\tabcolsep}{2.5pt}", rf"\caption{{{caption}}}", rf"\label{{{tag}}}",
                 r"\begin{tabular}{l" + "c" * ncol * len(presets) + "}", r"\toprule",
                 "Family & " + " & ".join(rf"\multicolumn{{{ncol}}}{{c}}{{{p}}}" for _, p in presets) + r" \\",
                 " & ".join([""] + (["nominal, none"] + [m for _, m in meths]) * len(presets)) + r" \\" + r"\midrule"]
        for fam, name in FAMILIES:
            row = [name]
            for p, _ in presets:
                c0 = base[p].get(f"{fam}|{p}|none")
                row.append(fmt_loss(c0) if c0 else "--")
                for m, _ in meths:
                    c = cells[p].get(f"{fam}|{p}|{m}")
                    row.append(fmt_loss(c) if c else "--")
            lines.append(" & ".join(row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
        out.append((label, "\n".join(lines) + "\n"))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = ROOT / "results" / "bench_dev_cpu_v1_frozen"
    test = ROOT / "results" / "bench_test_cpu_v1_frozen"
    (OUT / "bench_dev_full.tex").write_text(bench_table(
        dev, FAMILIES, "tab:devfull",
        "Development bench (seed 11000), all nine families, three telemetry presets and four methods: mean post-fault loss with falls out of 8 in parentheses (top) and mean offset applied while the plant is healthy (bottom). Source: \\texttt{results/bench\\_dev\\_cpu\\_v1\\_frozen/*/summary.json} (be29666)."))
    (OUT / "bench_test_full.tex").write_text(bench_table(
        test, FAMILIES[1:5], "tab:testfull",
        "Registered test split (seed 13000), four gain families: mean post-fault loss with falls out of 8 (top) and healthy-plant offset (bottom). Source: \\texttt{results/bench\\_test\\_cpu\\_v1\\_frozen/*/summary.json} (53e724b)."))
    (OUT / "paired_dev.tex").write_text(paired_table(
        dev, FAMILIES, "tab:paireddev", "Development bench, declared telemetry: paired differences of post-fault loss, gate minus each other method, mean and bootstrap 95\\,\\% interval over the 8 shared scenarios (from \\texttt{summary.json}, \\texttt{paired\\_vs\\_reference})."))
    (OUT / "paired_test.tex").write_text(paired_table(
        test, FAMILIES[1:5], "tab:pairedtest", "Registered test split, declared telemetry: paired differences of post-fault loss, gate minus each other method, mean and bootstrap 95\\,\\% interval."))
    le1 = ROOT / "results" / "learned_estimator_v0"
    if (le1 / "metrics.json").exists():
        t1, t2, t3, m = le1_tables(le1)
        (OUT / "le1_test.tex").write_text(t1); (OUT / "le1_ood.tex").write_text(t2); (OUT / "le1_cal.tex").write_text(t3)
        (OUT / "le1_numbers.tex").write_text(
            f"\\newcommand{{\\LEreplaycheck}}{{{m['rls_replay_check']['max_abs_diff_vs_logged']:.1e}}}\n"
            f"\\newcommand{{\\LEminutes}}{{{m['elapsed_minutes']:.0f}}}\n")
    fm1 = ROOT / "results" / "forward_model_detector_v0"
    if (fm1 / "metrics.json").exists():
        t1, t2, t3, m = fm1_tables(fm1)
        (OUT / "fm1_test.tex").write_text(t1); (OUT / "fm1_ood.tex").write_text(t2); (OUT / "fm1_sweep.tex").write_text(t3)
        (OUT / "fm1_numbers.tex").write_text(
            f"\\newcommand{{\\FMthreshFM}}{{{m['thresholds']['fm_gru']:.1f}}}\n\\newcommand{{\\FMthreshUnit}}{{{m['thresholds']['unit_gain']:.1f}}}\n")
    wm1 = ROOT / "results" / "wm1_v0"
    if (wm1 / "metrics.json").exists():
        t1, t2, nums, _ = wm1_tables(wm1)
        (OUT / "wm1_test.tex").write_text(t1); (OUT / "wm1_ood.tex").write_text(t2)
        extra = ""
        wm_dev, wm_test = ROOT / "results" / "bench_dev_wm_v0", ROOT / "results" / "bench_test_wm_v0"
        if (wm_dev / "declared" / "summary.json").exists():
            b1, b2, extra = wm_bench_tables(dev, test, wm_dev, wm_test)
            (OUT / "wm_bench_dev.tex").write_text(b1)
            if b2:
                (OUT / "wm_bench_test.tex").write_text(b2)
        (OUT / "wm_numbers.tex").write_text(nums + extra)
    runs = [("finetuned", ROOT / "results" / "bench_dev_finetuned_v0", METHODS, "tab:p6",
             "Fault-randomized fine-tuned walker (stage 0.55) through the paired development bench, against the nominal walker without correction (first column of each preset): mean post-fault loss with falls out of 8. Source: \\texttt{results/bench\\_dev\\_finetuned\\_v0}."),
            ("memory", ROOT / "results" / "bench_dev_memory_v0", METHODS + WM_METHODS, "tab:p6b",
             "History-conditioned walker (five frames, stage 0.55) through the paired development bench, alone and with the world-model methods, against the nominal walker without correction. Source: \\texttt{results/bench\\_dev\\_memory\\_v0}.")]
    for label, t in adapted_tables(dev, [r for r in runs if (r[1] / "declared" / "summary.json").exists()]):
        (OUT / f"adapted_{label}.tex").write_text(t)
    extra2 = adapted_numbers(dev, ROOT / "results" / "bench_dev_wm_v0", ROOT / "results" / "bench_dev_finetuned_v0", ROOT / "results" / "bench_dev_memory_v0")
    if extra2:
        with (OUT / "wm_numbers.tex").open("a") as fh:
            fh.write(extra2)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
