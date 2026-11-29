"""Retrospective diagnostics keep joint scope and pairing denominators explicit."""
import tempfile
from pathlib import Path
import unittest

from scripts.summarize_g3_screen import offset_statistics, retrospective_pair, summarize
from tests.test_g3_instrumented_audit import save_json


class ScreenSummaryTests(unittest.TestCase):
    def test_nonleg_intervention_is_visible_in_all_joint_summary(self):
        rows = [{"tick": t, "finite": True, "effective_offset_rad": [0., x]}
                for t, x in enumerate((0., .02, .04, 0.))]
        all_joints = offset_statistics(rows, [0, 1])
        legs = offset_statistics(rows, [0])
        self.assertEqual(all_joints["nonzero_ticks"], 2)
        self.assertAlmostEqual(all_joints["max_abs_offset_rad"], .04)
        self.assertAlmostEqual(all_joints["mean_per_tick_max_abs_offset_rad"], .015)
        self.assertAlmostEqual(all_joints["mean_jointwise_abs_offset_rad"], .0075)
        self.assertEqual(legs["nonzero_ticks"], 0)
        self.assertEqual(legs["max_abs_offset_rad"], 0)

    def test_pre_intervention_positions_include_state_before_first_action(self):
        left = [{"tick": t, "finite": True, "effective_offset_rad": [0.],
                 "pose_pre_xyz": [float(t), 0., 1.]} for t in range(5)]
        right = [{"tick": t, "finite": True, "effective_offset_rad": [.02 if t >= 2 else 0.],
                  "pose_pre_xyz": [float(t), 0. if t <= 2 else .3, 1.]} for t in range(5)]
        a = {"episode_id": "none", "method": "none", "seed": 1, "fault_gain": 0.7,
             "config": {"fault_onset": 4}}
        b = dict(a, episode_id="gate", method="heuristic_gate")
        result = retrospective_pair(a, b, left, right)
        self.assertEqual(result["first_actual_intervention_tick_either_arm"], 2)
        self.assertEqual(result["pre_intervention_positions"]["compared_ticks"], 3)
        self.assertEqual(result["pre_intervention_positions"]["rms_xy_separation_m"], 0)
        self.assertGreater(result["pre_fault_positions"]["rms_xy_separation_m"], 0)

    def test_wrong_or_partial_protocol_is_rejected_before_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = root / "manifest.json"
            save_json(plan, {"protocol_id": "G3-INSTRUMENTED-SCREEN-20261128", "arms": [{"id": "only_one"}]})
            with self.assertRaisesRegex(ValueError, "nine-episode"):
                summarize(plan, root, root / "out", "a"*40, make_figures=False)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
