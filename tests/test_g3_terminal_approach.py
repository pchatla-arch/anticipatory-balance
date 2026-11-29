"""Focused checks for the retrospective terminal-window reader; no physics."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_g3_terminal_approach.py"
spec = importlib.util.spec_from_file_location("terminal_approach", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def fixture(stall=False):
    rows = []
    for tick in range(1200):
        before = -3 + min(tick, 1100 if stall else 1200) * .006
        after = -3 + min(tick + 1, 1100 if stall else 1200) * .006
        rows.append({"tick": tick, "pose_pre_xyz": [before, 0., .75],
                     "pose_post_xyz": [after, 0., .75], "command": [.4, 0., 0.],
                     "velocity_body_post_mps": [.0 if stall and tick >= 1100 else .3, 0., 0.],
                     "yaw_pre_rad": 0., "yaw_post_rad": 0., "time_pre_s": tick * .02,
                     "time_post_s": (tick + 1) * .02, "finite": True,
                     "navigator_reason": "detour", "cylinder_contact": False, "fell": False})
    config = {"adapter": "none", "fault_gain": 1., "seed": 20261128, "steps": 1200,
              "goal_x": 5., "fault_onset": 200, "fault_return": 900}
    status = {"source_commit": analysis.SOURCE_COMMIT, "executed_control_steps": 1200,
              "ended_at_step": 1199, "timeout": True, "goal_reached": False, "last_reason": "timeout",
              "final_goal_distance_m": 5 - rows[-1]["pose_post_xyz"][0]}
    manifest = {"source_commit": analysis.SOURCE_COMMIT, "goal_radius_m": .2, "dt_s": .02}
    return rows, config, status, manifest


class TerminalApproachTest(unittest.TestCase):
    def test_exact_window_uses_pre_first_and_post_last(self):
        result = analysis.analyze_episode("healthy_none", *fixture())
        self.assertEqual(result["window_ticks_inclusive"], [1100, 1199])
        self.assertAlmostEqual(result["goal_distance_reduction_m"], .6, places=12)
        self.assertAlmostEqual(result["mean_goal_approach_speed_mps"], .3, places=12)
        self.assertEqual(result["ticks_decreasing_goal_distance"], 100)
        self.assertTrue(result["continuous_observed_goal_approach"])
        self.assertEqual(result["original_outcome"], "timeout")

    def test_stall_does_not_inherit_positive_conclusion(self):
        result = analysis.analyze_episode("healthy_none", *fixture(stall=True))
        self.assertEqual(result["goal_distance_reduction_m"], 0)
        self.assertEqual(result["ticks_decreasing_goal_distance"], 0)
        self.assertFalse(result["continuous_observed_goal_approach"])

    def test_discontinuous_or_nonfinite_or_missing_tick_input_fails(self):
        for defect in ("discontinuous", "nonfinite", "missing"):
            with self.subTest(defect=defect):
                rows, config, status, manifest = fixture()
                if defect == "discontinuous":
                    rows[1101]["pose_pre_xyz"][0] += .1
                elif defect == "nonfinite":
                    rows[-1]["command"][0] = math.nan
                else:
                    del rows[1100]
                with self.assertRaises(ValueError):
                    analysis.analyze_episode("healthy_none", rows, config, status, manifest)

    def test_command_law_handles_acceptance_and_turn_in_place(self):
        self.assertEqual(analysis.goal_target_command([4.9, 0], 0, [5, 0]), (0, 0))
        self.assertEqual(analysis.goal_target_command([0, 0], math.pi / 2, [5, 0]), (0, -.5))
        self.assertEqual(analysis.goal_target_command([0, 0], 0, [5, 0]), (.4, 0))

    def test_git_blob_verification_rejects_modified_input(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory).resolve()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            path = repo / "trace.jsonl"
            path.write_bytes(b'{"tick": 0}\n')
            subprocess.run(["git", "-C", str(repo), "add", path.name], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                            "commit", "-qm", "fixture"], check=True)
            commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            raw, provenance = analysis.verify_file(repo, commit, path)
            self.assertTrue(provenance["matches_commit"])
            self.assertEqual(raw, path.read_bytes())
            path.write_bytes(b'{"tick": 1}\n')
            with self.assertRaisesRegex(ValueError, "differs"):
                analysis.verify_file(repo, commit, path)

    def test_output_does_not_overwrite_or_enter_results_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            repo = root / "results"
            repo.mkdir()
            with self.assertRaisesRegex(ValueError, "read-only"):
                analysis.write_report({}, repo / "new.json", repo)
            target = analysis.write_report({"test": True}, root / "audit.json", repo)
            with self.assertRaises(FileExistsError):
                analysis.write_report({}, target, repo)

    def test_direct_help_needs_no_repo_import_or_runtime(self):
        completed = subprocess.run([sys.executable, "-S", str(SCRIPT), "--help"],
                                   cwd=tempfile.gettempdir(), capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--source-repo", completed.stdout)


if __name__ == "__main__":
    unittest.main()
