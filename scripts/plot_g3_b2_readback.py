#!/usr/bin/env python3
"""Plot the preserved nine-episode screen using retrospective B2 eligibility.

Inputs are the audited phase/offset CSV and the independent B2 readback CSV.
Original figures and all experimental records remain read-only. The incomplete
severe-off fault window is annotated as diagnostic only, never plotted as an
eligible primary or assigned zero. No controller/simulator code is imported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "docs/adaptive_execution/review_audits/2026-11-28/g3_screen"
RESULTS_REVISION = "756b9c97887a0c97301f8fc227c9c4c25e2c5254"
EXPECTED_IDS = (
    "healthy_none", "healthy_gate", "moderate_none", "moderate_gate",
    "severe_none", "severe_gate", "severe_inverse",
    "healthy_none_repeat", "moderate_none_repeat",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    result = {row["episode_id"]: row for row in records}
    if len(result) != len(records) or set(result) != set(EXPECTED_IDS):
        raise ValueError(f"Expected the nine unique frozen-screen episode IDs: {path}")
    return result


def boolean(value: str) -> bool:
    if value not in {"True", "False"}:
        raise ValueError(f"Invalid CSV boolean: {value!r}")
    return value == "True"


def finite(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite plotted value: {value!r}")
    return result


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def plot(phase_csv: Path, b2_csv: Path, output_prefix: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    phase = read_csv(phase_csv)
    b2 = read_csv(b2_csv)
    rows = [phase[key] for key in EXPECTED_IDS]
    new = [b2[key] for key in EXPECTED_IDS]
    eligible = [boolean(row["b2_primary_eligible"]) for row in new]
    outcomes = [row["outcome"] for row in new]
    if sum(eligible) != 8 or outcomes.count("goal") != 3 or outcomes.count("timeout") != 5 or outcomes.count("fall") != 1:
        raise ValueError("Frozen-screen outcome or B2 eligibility counts changed")
    for old, current in zip(rows, new):
        assert int(old["executed_ticks"]) == int(current["ticks"])
        assert int(old["fault_observed_ticks"]) == int(current["observed_window_ticks"])
        assert abs(finite(old["goal_distance_m"]) - finite(current["final_goal_distance_m"])) < 1e-12
        expected_outcome = "fall" if boolean(old["environment_fall_flag"]) else "goal" if boolean(old["goal_reached"]) else "timeout" if boolean(old["timeout"]) else "other"
        assert current["outcome"] == expected_outcome
        if boolean(current["b2_primary_eligible"]):
            assert int(current["observed_window_ticks"]) == 700
            rmse = finite(current["b2_primary_forward_rmse_mps"])
            mse = finite(current["b2_primary_forward_mse_m2_s2"])
            assert abs(rmse * rmse - mse) < 1e-12
            assert abs(rmse - finite(old["fault_observed_forward_rmse_mps_DIAGNOSTIC"])) < 1e-12
        else:
            assert current["episode_id"] == "severe_none"
            assert current["b2_primary_forward_mse_m2_s2"] == ""
            assert current["b2_primary_forward_rmse_mps"] == ""
    legacy_paths = [phase_csv.parent / "figures" / f"outcome_phase_diagnostics.{ext}" for ext in ("png", "pdf")]
    legacy_before = {relative(path): sha256(path) for path in legacy_paths if path.exists()}
    if output_prefix.name == "outcome_phase_diagnostics":
        raise ValueError("The preserved legacy figure must not be overwritten")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10.5, "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(3, 1, figsize=(10.6, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.05, 1.18, 1.0]})
    fig.subplots_adjust(left=.095, right=.985, top=.87, bottom=.145, hspace=.34)
    fig.suptitle("G3 screen: outcomes, B2 window eligibility and applied correction", fontsize=14, y=.977)
    fig.text(.5, .943, "Retrospective B2 rule: 8/9 primary windows, including all five timeouts", ha="center", fontsize=11.5)
    fig.text(.5, .915, "One development seed + two repeats; original outcomes and legacy audit fields preserved", ha="center", fontsize=10.5, color="#444444")

    x = np.arange(9)
    outcome_colors = {"goal": "#267e66", "timeout": "#b17b2c", "fall": "#a83f38"}
    duration = [int(row["ticks"]) * .02 for row in new]
    axes[0].bar(x, duration, color=[outcome_colors[outcome] for outcome in outcomes], width=.68)
    axes[0].axhline(24, color="#7a7a7a", linestyle="--", linewidth=.8, zorder=0)
    for index, (outcome, seconds) in enumerate(zip(outcomes, duration)):
        label = "fall flag" if outcome == "fall" else outcome
        axes[0].text(index, seconds + .45, label, ha="center", va="bottom", fontsize=9.5)
    axes[0].set(ylabel="Observed duration (s)", ylim=(0, 28.5),
                title="A  All nine outcomes retained: 3 goals, 5 timeouts, 1 fall flag")

    phase_specs = (
        ("pre_fault", "Pre-fault diagnostic", "#929ba4", -.23),
        ("fault", "B2 primary (full window)", "#347daf", 0),
        ("recovery", "Recovery diagnostic", "#b69b55", .23),
    )
    plotted_phases = {}
    for phase_name, label, color, dx in phase_specs:
        values = []
        for old, current in zip(rows, new):
            if phase_name == "fault":
                value = finite(current["b2_primary_forward_rmse_mps"]) if boolean(current["b2_primary_eligible"]) else float("nan")
            else:
                text = old[f"{phase_name}_observed_forward_rmse_mps_DIAGNOSTIC"]
                value = finite(text) if text else float("nan")
            values.append(value)
        plotted_phases[phase_name] = [value if math.isfinite(value) else None for value in values]
        axes[1].bar(x + dx, values, width=.23, color=color, label=label, zorder=3)
    severe_index = EXPECTED_IDS.index("severe_none")
    partial = finite(rows[severe_index]["fault_observed_forward_rmse_mps_DIAGNOSTIC"])
    axes[1].axvspan(severe_index - .37, severe_index + .37, facecolor="#f7eeee",
                    edgecolor="#bda4a4", hatch="///", alpha=.55, linewidth=.6, zorder=0)
    axes[1].text(severe_index, .292,
                 f"No primary\n111/700 ticks\n{partial:.3f} m/s\ndiagnostic only",
                 ha="center", va="top", fontsize=8.8,
                 bbox={"boxstyle": "round,pad=.22", "facecolor": "white", "edgecolor": "#a83f38", "linewidth": .8}, zorder=5)
    axes[1].set(ylabel="Forward RMSE (m/s)", ylim=(0, .31))
    axes[1].set_title("B  Complete valid fault windows remain primary when the goal times out", pad=28)
    axes[1].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.005), frameon=False,
                    fontsize=9, columnspacing=1.3, handlelength=1.4, borderaxespad=0)

    offset_specs = (
        ("all_joints", "All 29 joints", "#3c566e", -.23),
        ("leg_joints", "12 leg joints", "#267e66", 0),
        ("nonleg_joints", "17 other joints", "#965d9c", .23),
    )
    offsets = {}
    for scope, label, color, dx in offset_specs:
        values = [finite(row[f"{scope}_mean_per_tick_max_abs_offset_rad"]) for row in rows]
        offsets[scope] = values
        axes[2].bar(x + dx, values, width=.23, color=color, label=label)
    axes[2].set(ylabel="Mean per-tick max |offset| (rad)", ylim=(0, .175),
                title="C  Applied-correction scope over each observed episode")
    axes[2].legend(ncol=3, loc="upper left", frameon=False, fontsize=9.5)

    labels = ["Healthy\noff", "Healthy\ngate", "0.70\noff", "0.70\ngate", "0.55\noff",
              "0.55\ngate", "0.55\ninverse", "Healthy\noff repeat", "0.70\noff repeat"]
    labels = [label + f"\n{row['observed_window_ticks']}/700" for label, row in zip(labels, new)]
    axes[2].set_xticks(x, labels)
    axes[2].set_xlim(-.6, 8.6)
    for ax in axes:
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    fig.text(.095, .063,
             "Hatching marks the incomplete severe-off fault window: its 1.109 m/s diagnostic is annotated,\n"
             "not plotted as a primary or ranked against complete windows. Recovery covers only observed ticks.\n"
             "Labels show observed/700 fault ticks, [200, 900), at 50 Hz. Primary: complete, finite, fall-free, configured-contact-free.",
             fontsize=8.8, va="top", color="#444444", linespacing=1.35)

    png = output_prefix.with_suffix(".png")
    pdf = output_prefix.with_suffix(".pdf")
    fig.savefig(png, dpi=200, facecolor="white")
    fig.savefig(pdf, facecolor="white", metadata={"Title": "G3 screen under retrospective B2 window eligibility", "Author": "Prasuna Chatla", "CreationDate": None, "ModDate": None})
    plt.close(fig)
    legacy_after = {relative(path): sha256(path) for path in legacy_paths if path.exists()}
    assert legacy_before == legacy_after
    manifest = {
        "schema_version": 1,
        "plot_kind": "new derived figure; legacy figures preserved",
        "scientific_results_revision": RESULTS_REVISION,
        "source_rule": "Retrospective B2 eligibility for the frozen screen; timeout does not withhold a complete, finite, fall-free, configured-contact-free window.",
        "script": {"path": relative(Path(__file__)), "sha256": sha256(Path(__file__))},
        "inputs": [{"path": relative(path), "sha256": sha256(path)} for path in (phase_csv, b2_csv)],
        "outputs": [{"path": relative(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in (png, pdf)],
        "legacy_figure_sha256_unchanged": legacy_after,
        "episode_order": list(EXPECTED_IDS), "duration_s": duration,
        "outcomes": outcomes, "b2_primary_eligible": eligible,
        "phase_rmse_mps_plotted": plotted_phases,
        "severe_off_incomplete_fault_window_diagnostic": {"observed_ticks": 111, "expected_ticks": 700, "rmse_mps": partial, "primary": None, "encoding": "annotated text in hatched column; no primary bar"},
        "offset_means_rad": offsets,
        "checks": {"nine_unique_episodes": True, "outcomes_match_phase_csv": True,
                   "ticks_and_goal_distances_match": True, "eight_eligible_windows": True,
                   "all_five_timeouts_primary_eligible": all(eligible[i] for i, outcome in enumerate(outcomes) if outcome == "timeout"),
                   "primary_rmse_matches_phase_diagnostic": True,
                   "legacy_figures_unchanged": True},
        "runtime": {"python": platform.python_version(), "matplotlib": matplotlib.__version__},
    }
    manifest_path = output_prefix.with_suffix(".provenance.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return {"png": relative(png), "pdf": relative(pdf), "provenance": relative(manifest_path), "primary_eligible": sum(eligible)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-csv", type=Path, default=DEFAULT_BASE / "episode_summary.csv")
    parser.add_argument("--b2-csv", type=Path, default=DEFAULT_BASE / "b2_eligibility_readback.csv")
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_BASE / "figures/outcome_phase_diagnostics_b2")
    args = parser.parse_args()
    print(json.dumps(plot(args.phase_csv.resolve(), args.b2_csv.resolve(), args.output_prefix.resolve()), indent=2))


if __name__ == "__main__":
    main()
