#!/usr/bin/env python3
"""Body results figure from result files (no typed numbers).

(a) held-out falls at gain 0.55 per decision rule (n=64, Wilson 95%), (b) recovery window: falls vs oracle-correction delay (dev, n=32).
Output: paper/figures/results_main.{pdf,png}
"""
import csv, glob
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ARMS = [("none", "no correction", "wait"), ("heuristic_gate", "confidence gate", "wait"), ("wm_inverse", "uncertainty weight", "wait"),
        ("estimated_inverse", "RLS inverse", "act"), ("wm_cautious", "cautious law", "act"), ("wm_rollout", "imagined outcome", "act"),
        ("oracle", "oracle", "ref")]
COL = {"wait": "#c0504d", "act": "#2f6f9f", "ref": "#7f7f7f"}
Z = 1.959964

def wilson(k, n):
    p = k / n; den = 1 + Z * Z / n; c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0, c - h), min(1, c + h)

path = sorted(glob.glob(str(ROOT / "results/gpu_confirm_n64_*/nominal/declared/episodes.csv")))[-1]
falls, n = defaultdict(int), defaultdict(int)
for r in csv.DictReader(open(path)):
    if r["family"] == "gain_055":
        n[r["method"]] += 1; falls[r["method"]] += r["fell"] == "True"
rows = defaultdict(list)
for r in csv.DictReader(open(ROOT / "results/trec_dev_oracle_delay_v0/episodes.csv")):
    rows[r["method"]].append(r["fell"] == "True")
ks = sorted(int(m.rsplit("_", 1)[1]) for m in rows if m.startswith("oracle_delay_"))
fk = [sum(rows[f"oracle_delay_{k}"]) / len(rows[f"oracle_delay_{k}"]) for k in ks]
nn = len(rows["none"]); f0 = sum(rows["none"]) / nn

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.05), gridspec_kw={"width_ratios": [1.25, 1]})
a = ax[0]
for i, (m, lab, kind) in enumerate(ARMS):
    p = falls[m] / n[m]; lo, hi = wilson(falls[m], n[m])
    a.barh(i, p, color=COL[kind], height=0.62)
    a.errorbar(p, i, xerr=[[p - lo], [hi - p]], color="k", lw=0.8, capsize=2)
    a.text(1.02, i, f"{falls[m]}/{n[m]}", va="center", fontsize=7)
a.set_yticks(range(len(ARMS))); a.set_yticklabels([x[1] for x in ARMS]); a.invert_yaxis()
a.set_xlim(0, 1.15); a.set_xticks([0, .5, 1]); a.set_xlabel("fall rate at 45% gain loss (95% Wilson)")
a.set_title("(a) waiting falls, acting at once does not", fontsize=8, loc="left")
b = ax[1]
b.plot(ks, fk, "o-", color="#2f6f9f", ms=3, lw=1)
b.axhline(f0, color="#c0504d", ls="--", lw=0.8); b.text(1, f0 - 0.07, "never corrected", color="#c0504d", fontsize=6.5)
safe = max([k for k in ks if all(rows[f"oracle_delay_{j}"].count(True) == 0 for j in ks if j <= k)])
b.axvline(safe, color="0.5", ls=":", lw=0.8); b.text(safe + 1, 0.5, f"no falls\nup to {safe} ticks\n({safe*20} ms)", fontsize=6.5, color="0.3")
b.set_xlabel("correction delay (ticks of 20 ms)"); b.set_ylabel("fall rate")
b.set_ylim(-0.03, 1.05); b.set_title(f"(b) the recovery window (dev, n={nn})", fontsize=8, loc="left")
fig.tight_layout()
out = ROOT / "paper/figures"
fig.savefig(out / "results_main.pdf"); fig.savefig(out / "results_main.png", dpi=200)
