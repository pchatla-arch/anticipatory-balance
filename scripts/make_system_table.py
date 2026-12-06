#!/usr/bin/env python3
"""Appendix K controller table, generated from result files (declared telemetry, development split).
  python scripts/make_system_table.py --out paper/aa228_final/tables/system_controllers.tex"""
import argparse, json
from pathlib import Path

R = Path("results")


def cells(run):
    return json.load(open(R / run / "declared" / "summary.json"))["cells"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/aa228_final/tables/system_controllers.tex")
    a = ap.parse_args()
    fz, wm = cells("bench_dev_cpu_v1_frozen"), cells("bench_dev_wm_v0")
    met = json.load(open(R / "wm1_v0" / "metrics.json"))["test"]
    rows = [
        ("none", "---", "none", fz), ("estimated\\_inverse", "RLS", "estimated_inverse", fz),
        ("heuristic\\_gate", "RLS, five frozen tests", "heuristic_gate", fz), ("oracle", "true gain (privileged)", "oracle", fz),
        ("wm\\_inverse", "RSSM, uncertainty weight", "wm_inverse", wm), ("wm\\_rollout", "RSSM, imagined outcome", "wm_rollout", wm),
    ]
    out = ["\\begin{table}[!t]\\centering\\caption{The six execution-layer arms on the frozen walker, development split, declared telemetry "
           "(generated from \\texttt{results/bench\\_dev\\_*}). Falls are out of 8; loss is the mean post-fault squared velocity error (lower is better); "
           "harm is the mean spurious offset on a healthy plant.}\\label{tab:system}\\small",
           "\\begin{tabular}{@{}llrrrr@{}}\\toprule", "arm & belief / weight & falls @0.55 & loss @0.55 & loss @0.70 & harm (rad)\\\\\\midrule"]
    for name, bel, key, src in rows:
        c55, c70, ch = src[f"gain_055|declared|{key}"], src[f"gain_070|declared|{key}"], src[f"healthy|declared|{key}"]
        out.append(f"\\texttt{{{name}}} & {bel} & {round(c55['fall_rate'] * c55['n'])} & {c55['mean_postfault_loss']:.3f} & "
                   f"{c70['mean_postfault_loss']:.3f} & {ch['mean_harmful_offset_rad']:.4f}\\\\")
    out += ["\\bottomrule\\end{tabular}\\end{table}"]
    m = met["gain_055|declared|none"]
    out.append(f"\\newcommand{{\\sysSettleRls}}{{{m['rls']['settle_median_ticks']:.0f}}}\\newcommand{{\\sysSettleWm}}{{{m['wm']['settle_median_ticks']:.0f}}}")
    Path(a.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
