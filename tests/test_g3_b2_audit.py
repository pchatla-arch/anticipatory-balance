"""Reporting-only guards for malformed B2 records and fault-window eligibility."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_g3_b2 import audit_plan_episode, paired


class B2AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "s11_moderate_gate"
        self.path.mkdir()
        self.leg = [True, False]
        self.arm = {"id": self.path.name, "directory": self.path.name, "cell": "moderate_gate",
                    "adapter": "heuristic_gate", "fault_gain": 0.7, "seed": 11}
        self.config = {"adapter": "heuristic_gate", "fault_gain": 0.7, "seed": 11,
                       "steps": 12, "fault_onset": 2, "fault_return": 6}
        self.plan = {"common": {k: self.config[k] for k in ("steps", "fault_onset", "fault_return")}}
        self.manifest = {"source_commit": "a" * 40}
        self.status = {"adapter_method": "heuristic_gate", "fault_gain_evaluation_only": 0.7,
                       "source_commit": "a" * 40, "last_reason": "timeout", "goal_reached": False,
                       "fell": False, "physical_contact_ticks": 0}
        self.rows = [{"tick": k, "finite": True, "nonfinite_fields": [],
                      "command": [0.2, 0.0, 0.0], "velocity_body_post_mps": [0.3, 0.0, 0.0],
                      "effective_offset_rad": [0.0, 0.0], "requested_offset_rad": [0.0, 0.0],
                      "bounded_step_offset_rad": [0.0, 0.0], "shadow_requested_offset_rad": [0.0, 0.0],
                      "fell": False, "parent_done": False, "cylinder_contact": False,
                      "contact_flags": [False, False]} for k in range(12)]
        self.save()

    def save(self):
        for name, value in (("config.json", self.config), ("run_status.json", self.status),
                            ("episode_manifest.json", self.manifest)):
            (self.path / name).write_text(json.dumps(value))
        (self.path / "control_trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))

    def audit(self):
        return audit_plan_episode(self.path, self.leg, self.arm, self.plan, self.manifest)

    def test_complete_timeout_retains_primary(self):
        r = self.audit()
        self.assertEqual(r["problems"], [])
        self.assertFalse(r["completed"])
        self.assertTrue(r["b2_primary_eligible"])
        self.assertAlmostEqual(r["b2_primary_forward_mse"], 0.01)

    def test_pairs_exclude_invalid_records_and_nonfinite_metrics(self):
        left = [{"seed": 11, "metric": 1.0, "problems": []},
                {"seed": 12, "metric": 100.0, "problems": ["config mismatch"]},
                {"seed": 13, "metric": float("nan"), "problems": []},
                {"seed": 14, "metric": float("inf"), "problems": []}]
        right = [{"seed": seed, "metric": 0.5, "problems": []} for seed in (11, 12, 13, 14)]
        result = paired(left, right, "metric", n_boot=100)
        self.assertEqual(result["seeds"], [11])
        self.assertEqual(result["diffs"], [0.5])
        self.assertEqual(result["ci95"], [0.5, 0.5])

    def test_missing_config_cannot_enter_primary_or_pairs(self):
        # A manifest fallback must not silently stand in for the missing plan evidence.
        self.manifest["config"] = self.config
        self.save()
        (self.path / "config.json").unlink()
        r = self.audit()
        self.assertTrue(any("config.json" in p for p in r["problems"]))
        self.assertIsNone(r["b2_primary_forward_mse"])
        self.assertFalse(r["b2_primary_eligible"])
        self.assertIsNone(paired([r], [r], "b2_primary_forward_mse")["mean"])

    def test_actual_arrays_override_a_claimed_finite_flag(self):
        fields = ("command", "velocity_body_post_mps", "effective_offset_rad",
                  "requested_offset_rad", "bounded_step_offset_rad", "shadow_requested_offset_rad")
        for field in fields:
            for value in (float("nan"), float("inf"), None, "0.0", True):
                with self.subTest(field=field, value=value):
                    old = self.rows[3][field][0]
                    self.rows[3][field][0] = value
                    self.save()
                    r = self.audit()
                    self.assertTrue(r["problems"])
                    self.assertIsNone(r["b2_primary_forward_mse"])
                    self.assertIsNone(paired([r], [r], "b2_primary_forward_mse")["mean"])
                    self.rows[3][field][0] = old

    def test_malformed_vector_shape_invalidates_record(self):
        self.rows[3]["effective_offset_rad"] = [0.0]
        self.save()
        r = self.audit()
        self.assertTrue(any("effective_offset_rad vector" in p for p in r["problems"]))
        self.assertIsNone(r["b2_primary_forward_mse"])

    def test_missing_tick_is_invalid_even_when_numeric_mean_is_available(self):
        self.rows.pop(3)
        self.save()
        r = self.audit()
        self.assertTrue(r["problems"])
        self.assertIsNone(r["b2_primary_forward_mse"])

    def test_early_termination_leaves_incomplete_window_and_no_primary(self):
        self.rows = self.rows[:4]
        self.rows[-1].update(fell=True, parent_done=True)
        self.status.update(fell=True, last_reason="fall")
        self.save()
        r = self.audit()
        self.assertEqual(r["problems"], [])
        self.assertEqual(r["window_coverage"], 0.5)
        self.assertIsNone(r["b2_primary_forward_mse"])
        self.assertTrue(r["fell"])

    def test_window_outcomes_withhold_primary_but_later_outcomes_do_not(self):
        for event in ("fall", "contact", "nonfinite"):
            for tick in (3, 10):
                with self.subTest(event=event, tick=tick):
                    row = self.rows[tick]
                    if event == "fall":
                        row.update(fell=True, parent_done=True)
                        self.status["fell"] = True
                    elif event == "contact":
                        row.update(cylinder_contact=True, contact_flags=[True, False])
                        self.status["physical_contact_ticks"] = 1
                    else:
                        row.update(finite=False, nonfinite_fields=["velocity_body_post_mps"])
                        row["velocity_body_post_mps"][0] = None
                    self.save()
                    r = self.audit()
                    self.assertEqual(r["problems"], [])
                    self.assertEqual(r["b2_primary_eligible"], tick >= 6)
                    if tick >= 6:
                        self.assertAlmostEqual(r["b2_primary_forward_mse"], 0.01)
                    else:
                        self.assertIsNone(r["b2_primary_forward_mse"])
                    self.assertTrue(r["fell"] if event == "fall" else r["cylinder_contact"]
                                    if event == "contact" else r["nonfinite_ticks"] > 0)
                    row.update(fell=False, parent_done=False, cylinder_contact=False,
                               contact_flags=[False, False], finite=True, nonfinite_fields=[])
                    row["velocity_body_post_mps"][0] = 0.3
                    self.status.update(fell=False, physical_contact_ticks=0)


if __name__ == "__main__":
    unittest.main()
