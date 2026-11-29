"""Evidence and endpoint contracts; no simulator or GPU is claimed by these tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from foresight.adaptive.navigation_evidence import (
    append_record, finite_fields, post_step_outcome, source_ages, write_json,
)
from scripts.eval_g3_depth_actuator import main, parse_args


class NavigationEvidenceTests(unittest.TestCase):
    def test_direct_cli_help_works_without_pythonpath_or_repo_cwd(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "eval_g3_depth_actuator.py"
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(script), "--help"], cwd=directory,
                env=environment, capture_output=True, text=True, timeout=20,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--heuristic-json", result.stdout)

    def outcome(self, **changed):
        values = dict(finite=True, cylinder_contact=False, fell=False,
                      parent_done=False, terminated=False,
                      navigator_reason="goal_reached", goal_distance_m=.19)
        values.update(changed)
        return post_step_outcome(**values)

    def test_failure_wins_over_pre_step_goal_signal(self):
        self.assertEqual(self.outcome(), "goal_reached")
        self.assertEqual(self.outcome(cylinder_contact=True), "stop_actual_cylinder_contact")
        self.assertEqual(self.outcome(fell=True), "fell")
        self.assertEqual(self.outcome(parent_done=True), "terminated_without_fall_flag")
        self.assertEqual(self.outcome(finite=False), "stop_nonfinite_state")

    def test_extra_physics_step_can_invalidate_goal_threshold(self):
        self.assertIsNone(self.outcome(goal_distance_m=.201))
        self.assertIsNone(self.outcome(navigator_reason="detour", goal_distance_m=.19))

    def test_streamed_rows_survive_interruption_without_final_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            with path.open("a") as stream:
                append_record(stream, {"tick": 0, "offset": [0.0]})
                # Read independently while producer remains open.
                self.assertEqual(json.loads(path.read_text())["tick"], 0)
                append_record(stream, {"tick": 1, "offset": [0.02]})
            self.assertEqual([json.loads(x)["tick"] for x in path.read_text().splitlines()], [0, 1])

    def test_nonfinite_measurements_are_retained_as_null_and_flagged(self):
        values = {"velocity": [0.1, float("nan")], "gain": [float("inf")], "offset": [0.0]}
        self.assertEqual(finite_fields(values), ["velocity", "gain"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            write_json(path, dict(values, file=Path("trace.jsonl")))
            data = json.loads(path.read_text())
            self.assertIsNone(data["velocity"][1])
            self.assertIsNone(data["gain"][0])
            self.assertEqual(data["file"], "trace.jsonl")
            self.assertNotIn("NaN", path.read_text())

    def test_source_age_preserves_missing_sample(self):
        self.assertEqual(source_ages([-1, 0, 7], 8), [-1, 8, 1])

    def test_healthy_gate_and_severe_inverse_are_supported_without_physics(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen = Path(directory) / "heuristic.json"
            frozen.write_text('{"rls": {}, "heuristic": {}}')
            for method, gain in (("heuristic_gate", "1.0"), ("estimated_inverse", ".55"), ("none", "1.0")):
                args = parse_args(["--out", str(Path(directory) / method),
                                   "--heuristic-json", str(frozen),
                                   "--adapter", method, "--fault-gain", gain])
                self.assertEqual(args.adapter, method)
                self.assertEqual(args.steps, 1200)

    def test_shadow_observer_requires_explicit_frozen_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                parse_args(["--out", str(Path(directory) / "none"), "--adapter", "none"])

    def test_dependency_failure_preserves_zero_step_attempt_and_empty_journals(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen = Path(directory) / "heuristic.json"
            frozen.write_text('{"rls": {}, "heuristic": {}}')
            output = Path(directory) / "failed"
            with mock.patch.dict("sys.modules", {"mujoco": None}):
                with self.assertRaises(ModuleNotFoundError):
                    main(["--out", str(output), "--heuristic-json", str(frozen)])
            status = json.loads((output / "run_status.json").read_text())
            self.assertEqual(status["result"], "FAILED_OR_INCOMPLETE")
            self.assertEqual(status["executed_control_steps"], 0)
            self.assertEqual(status["ended_at_step"], -1)
            self.assertEqual(status["error_type"], "ModuleNotFoundError")
            self.assertEqual((output / "control_trace.jsonl").read_text(), "")
            self.assertEqual((output / "frames.jsonl").read_text(), "")
            self.assertTrue(status["completed_utc"])


if __name__ == "__main__":
    unittest.main()
