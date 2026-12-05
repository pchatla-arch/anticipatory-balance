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
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
