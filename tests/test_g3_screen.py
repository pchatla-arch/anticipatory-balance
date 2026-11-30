"""Offline guards for the instrumented navigation screen; never allocate a pod."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("screen_under_test", ROOT / "scripts/run_g3_screen.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(screen.PLAN.read_text())

    def test_registered_screen_contains_severe_comparator_and_repeats(self):
        screen.validate_plan(self.plan)
        self.assertEqual(len(self.plan["arms"]), 9)
        severe = [a for a in self.plan["arms"] if a["fault_gain"] == .55]
        self.assertEqual({a["adapter"] for a in severe}, {"none", "heuristic_gate", "estimated_inverse"})
        self.assertEqual(sum(a["repetition"] == 1 for a in self.plan["arms"]), 2)

    def test_missing_negative_control_is_rejected(self):
        self.plan["arms"].pop(6)
        with self.assertRaisesRegex(ValueError, "nine-episode"):
            screen.validate_plan(self.plan)

    def test_altered_seed_or_order_is_rejected(self):
        for change in ("seed", "order"):
            plan = copy.deepcopy(self.plan)
            if change == "seed":
                plan["arms"][0]["seed"] = 1
            else:
                plan["arms"][0], plan["arms"][1] = plan["arms"][1], plan["arms"][0]
            with self.assertRaises(ValueError):
                screen.validate_plan(plan)

    def test_all_arms_receive_identical_frozen_observer_inputs(self):
        commands = [screen.episode_command("python", arm, self.plan["common"], Path("/tmp") / arm["id"])
                    for arm in self.plan["arms"]]
        for command in commands:
            self.assertIn("--render-video", command)
            self.assertEqual(command[command.index("--heuristic-json") + 1], str(screen.FROZEN))
            self.assertEqual(command[command.index("--fault-onset") + 1], "200")
            self.assertEqual(command[command.index("--fault-return") + 1], "900")

    def test_lifetime_counts_setup_from_provider_start(self):
        deadline = screen.budget_deadline(1000, 1300, .69, 3.0, 4.25)
        self.assertEqual(deadline, 1000 + 90 * 60 - 60)
        self.assertEqual(deadline - 1300, 5040)

    def test_cumulative_hours_tighten_limit(self):
        deadline = screen.budget_deadline(1000, 1000, .69, 3.0, 5.0)
        self.assertEqual(deadline, 1000 + 3600 - 60)

    def test_insufficient_money_or_old_pod_rejected(self):
        for current, spend, hours in ((1000, 4.3, 4.0), (6000, 3.0, 4.0), (1000, 3.0, 5.9)):
            with self.assertRaises(ValueError):
                screen.budget_deadline(1000, current, .69, spend, hours)

    def test_nonfinite_budget_and_expensive_gpu_rejected(self):
        for rate in (float("nan"), float("inf"), 1.09, 0, -.1):
            with self.assertRaises(ValueError):
                screen.budget_deadline(1000, 1000, rate, 3.0, 4.0)

    def test_preview_pins_source_and_plan_before_execution(self):
        manifest = screen.execution_manifest(self.plan, "a" * 40)
        self.assertEqual(manifest["source_commit"], "a" * 40)
        self.assertEqual(len(manifest["plan_sha256"]), 64)
        self.assertEqual(manifest["status"], "FROZEN_BEFORE_PHYSICS")


if __name__ == "__main__":
    unittest.main()
