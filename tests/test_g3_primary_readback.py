"""Scientific eligibility edge cases for the independent raw-blob readback."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "readback", Path(__file__).resolve().parents[1] / "scripts/readback_g3_primary.py")
READBACK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READBACK)


def row(tick):
    return {"tick": tick, "finite": True, "nonfinite_fields": [],
            "command": [0.3, 0.0, 0.0], "velocity_body_post_mps": [0.5, 0.1, 0.0],
            "fell": False, "parent_done": False, "cylinder_contact": False,
            "contact_flags": [False] * 4}


class WindowEligibility(unittest.TestCase):
    def test_complete_window_does_not_require_goal(self):
        result = READBACK.window_measurement([row(i) for i in range(5)], 1, 4)
        self.assertTrue(result["b2_primary_eligible"])
        self.assertAlmostEqual(result["b2_primary_forward_mse_m2_s2"], 0.04)

    def test_later_failure_does_not_withhold_clean_window(self):
        rows = [row(i) for i in range(5)]
        rows[4].update(fell=True, parent_done=True, cylinder_contact=True, finite=False)
        rows[4]["velocity_body_post_mps"][0] = float("nan")
        self.assertTrue(READBACK.window_measurement(rows, 1, 4)["b2_primary_eligible"])

    def test_window_fall_or_contact_withholds(self):
        for field in ("fell", "parent_done", "cylinder_contact"):
            with self.subTest(field=field):
                rows = [row(i) for i in range(5)]
                rows[2][field] = True
                self.assertFalse(READBACK.window_measurement(rows, 1, 4)["b2_primary_eligible"])

    def test_truncation_and_duplicate_tick_withhold(self):
        for ticks in ([0, 1, 2], [0, 1, 2, 2, 3, 4]):
            self.assertFalse(READBACK.window_measurement([row(i) for i in ticks], 1, 4)["b2_primary_eligible"])

    def test_false_finite_flag_cannot_hide_nonfinite_value(self):
        rows = [row(i) for i in range(5)]
        rows[2]["velocity_body_post_mps"][0] = float("nan")
        result = READBACK.window_measurement(rows, 1, 4)
        self.assertFalse(result["b2_primary_eligible"])
        self.assertIsNone(result["b2_primary_forward_mse_m2_s2"])

    def test_contact_sensor_flag_alone_withholds(self):
        rows = [row(i) for i in range(5)]
        rows[2]["contact_flags"][1] = True
        self.assertFalse(READBACK.window_measurement(rows, 1, 4)["b2_primary_eligible"])


if __name__ == "__main__":
    unittest.main()
