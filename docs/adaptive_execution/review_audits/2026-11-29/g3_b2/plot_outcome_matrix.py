#!/usr/bin/env python3
"""Plot the registered attempt-2 outcome matrix from an independent raw readback."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
READBACK = HERE / "attempt2_full_readback.json"
data = json.loads(READBACK.read_text())
episodes = {r["episode_id"]: r for r in data["episodes"]}
seeds = [11, 12, 13, 14, 15]
cells = ["healthy_none", "healthy_gate", "moderate_none", "moderate_gate",
         "severe_none", "severe_gate", "severe_inverse"]
labels = ["Healthy / off", "Healthy / gate", "Gain 0.70 / off", "Gain 0.70 / gate",
          "Gain 0.55 / off", "Gain 0.55 / gate", "Gain 0.55 / inverse"]
codes = {"goal": "G", "stop_no_confirmed_depth_obstacle": "E", "fall": "F"}
colors = {"G": "#0072B2", "E": "#DDE1E5", "F": "#D55E00", "U": "#FFFFFF"}
matrix = [[codes[episodes[f"s{s}_{c}"]["outcome"]] if f"s{s}_{c}" in episodes else "U"
           for s in seeds] for c in cells]
counts = Counter(x for row in matrix for x in row)
assert counts == {"G": 6, "E": 25, "F": 1, "U": 3}, counts
assert data["errors"] == [] and data["primary_eligible_episodes"] == 6
assert {r["seed"] for r in episodes.values() if r["b2_primary_eligible"]} == {13}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.5, 4.75), facecolor="white")
fig.subplots_adjust(left=0.265, right=0.965, top=0.77, bottom=0.22)
for y, row in enumerate(matrix):
    for x, code in enumerate(row):
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1,
                               facecolor=colors[code], edgecolor="#85909A",
                               linewidth=0.75, hatch="///" if code == "U" else None))
        ax.text(x, y, code, ha="center", va="center", fontsize=14, weight="bold",
                color="white" if code in {"G", "F"} else "#1E2933",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6}
                if code == "U" else None)
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(6.5, -0.5)
ax.set_xticks(range(5), [f"Seed {s}" for s in seeds])
ax.set_yticks(range(7), labels)
ax.xaxis.tick_top()
ax.tick_params(axis="both", length=0, pad=8)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.text(0.03, 0.96, "G3-B2 attempt 2: registered outcomes", fontsize=16,
         weight="bold", va="top", color="#18242F")
fig.text(0.03, 0.885, "32 of 35 episodes observed; 6 complete, eligible tracking windows.",
         fontsize=11, color="#33424E")
handles = [Patch(facecolor=colors[c], edgecolor="#85909A",
                 hatch="///" if c == "U" else None, label=label)
           for c, label in [("G", "G  Goal (6)"), ("E", "E  Early stop (25)"),
                            ("F", "F  Fall (1)"), ("U", "U  Not run (3)")]]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.105),
           ncol=4, frameon=False, fontsize=10, handlelength=1.4, columnspacing=1.4)
fig.text(0.03, 0.075, "Eligible tracking evidence: seed 13 only (n = 1 scenario).", fontsize=10,
         weight="bold", color="#253442")
fig.text(0.03, 0.028, "Early stop: no confirmed depth obstacle at 30 ticks. Not run: no outcome observed.",
         fontsize=9.5, color="#4C5963")
for suffix in ("png", "pdf"):
    fig.savefig(HERE / f"outcome_matrix.{suffix}", dpi=220, facecolor="white",
                metadata={"Title": "G3-B2 attempt 2 registered outcome matrix"})
plt.close(fig)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

receipt = {
    "results_revision": data["results_revision"],
    "run_path": data["run_path"],
    "runtime_source_commit": data["runtime_source_commit"],
    "executed_plan_sha256": data["executed_plan_verification"]["actual_sha256"],
    "readback_implementation_sha256": data["readback_implementation_sha256"],
    "readback_json_sha256": sha256(READBACK),
    "readback_csv_sha256": sha256(HERE / "attempt2_full_readback.csv"),
    "plot_script_sha256": sha256(Path(__file__)),
    "output_sha256": {s: sha256(HERE / f"outcome_matrix.{s}") for s in ("png", "pdf")},
    "rows": cells, "columns": seeds, "matrix_codes": matrix,
    "legend": {"G": "observed goal", "E": "observed early perception stop at 30 ticks",
               "F": "observed fall", "U": "unexecuted; no observed outcome"},
    "counts": dict(counts), "eligible_windows": 6, "eligible_seeds": [13],
    "notes": "No uncertainty interval or population inference. Missing outcomes remain unobserved."
}
(HERE / "outcome_matrix.provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({"counts": dict(counts), "png": str(HERE / 'outcome_matrix.png')}))
