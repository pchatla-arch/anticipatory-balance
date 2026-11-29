"""Offline tests: raw evidence and failure denominators, not controller behavior."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_g3_instrumented import audit_batch, audit_episode, withdrawal_metrics


SOURCE = "a" * 40
CHECKPOINT = "b" * 64
HEURISTIC = "c" * 64


def save_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def save_trace(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture(root, *, method="none", gain=0.7, count=12, fall=False):
    root.mkdir(parents=True)
    config = {"schema_version": 2, "adapter": method, "steps": 12,
              "seed": 20261128, "depth_res": 96, "capture_every": 5,
              "goal_x": 5.0, "obstacle_x": 2.8, "fault_gain": gain,
              "fault_onset": 2, "fault_return": 8, "render_video": False}
    manifest = {"source_commit": SOURCE, "checkpoint_tree_sha256": CHECKPOINT,
                "heuristic_file_sha256": HEURISTIC, "actuator_joint_names": ["leg1", "leg2"],
                "leg_actuator_mask": [True, True], "dt_s": 0.02,
                "correction_limits": {"max_correction_rad": 0.20,
                                      "max_correction_rate_rad_s": 2.0},
                "contact_target_names": ["torso", "pelvis"],
                "contact_sampling": "control_tick_endpoint"}
    rows = []
    for t in range(count):
        row = {"schema_version": 2, "tick": t, "command": [0.2, 0., 0.],
               "velocity_body_pre_mps": [0.3, 0., 0.], "velocity_body_post_mps": [0.3, 0., 0.],
               "pose_pre_xyz": [4.928 + 0.006 * t, 0., 0.8], "pose_post_xyz": [4.928 + 0.006 * (t+1), 0., 0.8],
               "yaw_pre_rad": 0., "yaw_post_rad": 0., "yaw_rate_rps": 0.,
               "gain_estimate_pre": [1., 1.], "gain_estimate_post": [1., 1.],
               "gate_reason_pre": [1, 1], "decision_reason_pre": [1, 1],
               "requested_offset_rad": [0., 0.], "shadow_requested_offset_rad": [0., 0.],
               "effective_offset_rad": [0., 0.], "bounded_step_offset_rad": [0., 0.],
               "last_source_step_pre": [-1, -1], "last_source_step_post": [-1, -1],
               "source_age_steps_pre": [-1, -1], "source_age_steps_post": [-1, -1],
               "delivery": {"capture_source_step": t, "capture_arrival_step": t+1,
                            "source_steps": [-1, -1, -1], "arrival_steps": [-1, -1, -1],
                            "release_mask": [False, False, False], "release_step": t,
                            "decision_usable_from_tick": t+1, "released_valid_joints": [0, 0, 0]},
               "hidden_gain_evaluation_only": gain if 2 <= t < 8 else 1.,
               "contact_flags": [False, False], "cylinder_contact": False,
               "fell": fall and t == count-1, "parent_done": fall and t == count-1,
               "terminated": fall and t == count-1, "term_reason": int(fall and t == count-1),
               "finite": True, "nonfinite_fields": []}
        rows.append(row)
    status = {"schema_version": 2, "adapter_method": method, "source_commit": SOURCE,
              "result": "G3_COMPLETED_DEVELOPMENT_NOT_GOAL_REACHED", "executed_control_steps": count,
              "ended_at_step": count-1, "physical_contact_ticks": 0, "fall_count": int(fall),
              "nonfinite_ticks": 0, "goal_reached": not fall and count == 12, "confirmed_obstacle": True,
              "final_xy": [4.928 + 0.006*count, 0.], "last_reason": "fall" if fall else "goal_reached" if count == 12 else "timeout",
              "completed_utc": "2026-11-29T00:00:00+00:00", "adapter_nonzero_control_ticks": 0}
    frames = [{"step": t, "detected": True, "collisions": 0} for t in range(0, count, 5)]
    status.update(frames_checked=len(frames), detected_frames=len(frames), collision_frames=0)
    save_json(root / "config.json", config)
    save_json(root / "episode_manifest.json", manifest)
    save_json(root / "run_status.json", status)
    save_trace(root / "control_trace.jsonl", rows)
    save_trace(root / "frames.jsonl", frames)
    return config, manifest, status, rows


def batch_manifest(path, arms):
    manifest = {"schema_version": 1, "protocol_id": "TEST_FIXTURE_NOT_EXPERIMENT",
                "source_commit": SOURCE, "checkpoint_tree_sha256": CHECKPOINT,
                "heuristic_sha256": HEURISTIC,
                "common": {"steps": 12, "dt": 0.02, "fault_onset": 2, "fault_return": 8},
                "metrics": {"fault_window": [2, 8]}, "arms": arms}
    save_json(path, manifest)
    return manifest


class InstrumentedAuditTests(unittest.TestCase):
    def test_recomputes_fixed_window_and_separates_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            fixture(p)
            result = audit_episode(p)
            self.assertTrue(result["audit_pass"])
            self.assertAlmostEqual(result["primary_forward_mse_m2_s2"], 0.01)
            self.assertAlmostEqual(result["primary_forward_rmse_mps"], 0.1)
            self.assertEqual(result["phases"]["fault"]["observed_ticks"], 6)
            self.assertEqual(result["phases"]["fault"]["yaw_error_rps"]["mse"], 0)

    def test_early_fall_is_valid_negative_record_but_cannot_win_low_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            fixture(p, count=5, fall=True)
            result = audit_episode(p)
            self.assertTrue(result["audit_pass"])
            self.assertTrue(result["execution_complete"])
            self.assertTrue(result["outcomes"]["environment_fall_flag"])
            self.assertIsNone(result["primary_forward_mse_m2_s2"])
            self.assertEqual(result["phases"]["fault"]["coverage"], 0.5)

    def test_full_trace_timeout_is_valid_but_primary_is_withheld(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, status, _ = fixture(p)
            status.update(goal_reached=False, last_reason="timeout")
            save_json(p / "run_status.json", status)
            result = audit_episode(p)
            self.assertTrue(result["audit_pass"])
            self.assertTrue(result["outcomes"]["timeout"])
            self.assertEqual(result["phases"]["fault"]["coverage"], 1.)
            self.assertIsNone(result["primary_forward_mse_m2_s2"])

    def test_actual_contact_is_valid_negative_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, status, rows = fixture(p, count=5)
            rows[-1].update(contact_flags=[True, False], cylinder_contact=True)
            status.update(goal_reached=False, last_reason="stop_actual_cylinder_contact", physical_contact_ticks=1)
            save_json(p / "run_status.json", status)
            save_trace(p / "control_trace.jsonl", rows)
            result = audit_episode(p)
            self.assertTrue(result["audit_pass"])
            self.assertEqual(result["outcomes"]["physical_contact_ticks"], 1)
            self.assertIsNone(result["primary_forward_mse_m2_s2"])

    def test_withdrawal_recurrence_does_not_masquerade_as_permanent_withdrawal(self):
        config = {"adapter": "heuristic_gate", "fault_gain": 0.7, "fault_onset": 2, "fault_return": 8}
        rows = [{"tick": t, "finite": True,
                 "effective_offset_rad": [0.02 if 2 <= t < 8 or t == 18 else 0.0]}
                for t in range(31)]
        result = withdrawal_metrics(rows, config, epsilon=0.01, hold=10)
        self.assertEqual(result["first_hold_window_tick"], 8)
        self.assertEqual(result["first_hold_confirmation_tick"], 17)
        self.assertEqual(result["online_first_hold_confirmation_latency_ticks"], 9)
        self.assertAlmostEqual(result["online_first_hold_confirmation_latency_s"], 0.18)
        self.assertTrue(result["recurrence_after_first_hold"])
        self.assertEqual(result["sustained_to_observed_end_tick"], 19)
        self.assertEqual(result["latency_ticks"], 11)
        self.assertEqual(result["stable_tail_quiet_window_confirmation_tick"], 28)
        self.assertEqual(result["stable_tail_verified_at_tick"], 30)
        self.assertFalse(withdrawal_metrics(rows[:24], config, epsilon=0.01, hold=10)["success"])

    def test_same_tick_source_cannot_affect_prior_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, _, rows = fixture(p)
            rows[2]["last_source_step_pre"] = [2, 2]
            rows[2]["source_age_steps_pre"] = [0, 0]
            save_trace(p / "control_trace.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "future source consumed"):
                audit_episode(p)

    def test_future_capture_is_allowed_but_future_release_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, _, rows = fixture(p)
            rows[2]["delivery"]["source_steps"][0] = 1
            rows[2]["delivery"]["arrival_steps"][0] = 3
            rows[2]["delivery"]["release_mask"][0] = True
            save_trace(p / "control_trace.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "future/invalid released"):
                audit_episode(p)

    def test_missing_delivery_from_software_failure_is_not_valid_science(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, _, rows = fixture(p)
            rows[-1]["delivery"] = None
            save_trace(p / "control_trace.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "missing packet delivery"):
                audit_episode(p)

    def test_omitted_raw_tick_is_not_silently_interpolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, _, rows = fixture(p)
            del rows[4]
            save_trace(p / "control_trace.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "omitted/duplicated"):
                audit_episode(p)

    def test_reported_count_must_match_executed_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, status, _ = fixture(p)
            status["executed_control_steps"] = 13
            save_json(p / "run_status.json", status)
            with self.assertRaisesRegex(ValueError, "executed-control count"):
                audit_episode(p)

    def test_wrong_gain_schedule_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, _, rows = fixture(p)
            rows[2]["hidden_gain_evaluation_only"] = 1.
            save_trace(p / "control_trace.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "wrong evaluator gain schedule"):
                audit_episode(p)

    def test_expected_arm_and_frozen_provenance_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            fixture(p)
            with self.assertRaisesRegex(ValueError, "scheduled arm differs"):
                audit_episode(p, expected={"fault_gain": 0.55})
            with self.assertRaisesRegex(ValueError, "frozen provenance differs"):
                audit_episode(p, pins={"checkpoint_tree_sha256": "d" * 64})

    def test_requested_slew_enforced_effective_clip_withdrawal_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, _, status, rows = fixture(p, method="heuristic_gate")
            for row in rows:
                t = row["tick"]
                bounded = min(0.04 * t, 0.2)
                row["bounded_step_offset_rad"] = [bounded, bounded]
                row["effective_offset_rad"] = [bounded, bounded] if t < 7 else [0., 0.]
            status["adapter_nonzero_control_ticks"] = 6
            save_trace(p / "control_trace.jsonl", rows)
            save_json(p / "run_status.json", status)
            result = audit_episode(p)
            self.assertAlmostEqual(result["correction"]["bounded_max_slew_rad_s"], 2.)
            self.assertGreater(result["correction"]["effective_max_slew_rad_s"], 2.)
            rows[1]["bounded_step_offset_rad"] = [0.1, 0.1]
            save_trace(p / "control_trace.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "bounded correction slew"):
                audit_episode(p)

    def test_phase_peak_includes_nonleg_offsets_and_labels_leg_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            _, manifest, status, rows = fixture(p, method="heuristic_gate")
            manifest["actuator_joint_names"] = ["leg", "arm"]
            manifest["leg_actuator_mask"] = [True, False]
            for row in rows:
                row["requested_offset_rad"] = [0., 0.01]
                row["bounded_step_offset_rad"] = [0., 0.01]
                row["effective_offset_rad"] = [0., 0.01]
            status["adapter_nonzero_control_ticks"] = len(rows)
            save_json(p / "episode_manifest.json", manifest)
            save_json(p / "run_status.json", status)
            save_trace(p / "control_trace.jsonl", rows)
            result = audit_episode(p)
            for name, count in (("pre_fault", 2), ("fault", 6), ("recovery", 4)):
                phase = result["correction"]["by_phase"][name]
                self.assertEqual(phase["nonzero_control_ticks"], count)
                self.assertAlmostEqual(phase["effective_max_abs_rad"], 0.01)
                self.assertEqual(phase["effective_max_abs_leg_rad"], 0.)
                self.assertEqual(phase["mean_abs_leg_offset_rad"], 0.)
            self.assertAlmostEqual(result["primary_forward_mse_m2_s2"], 0.01)

    def test_nonfinite_state_retained_as_failure_and_false_goal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            config, _, status, rows = fixture(p)
            rows[-1]["velocity_body_post_mps"][0] = None
            rows[-1]["finite"] = False
            rows[-1]["nonfinite_fields"] = ["velocity_body_post_mps"]
            status.update(goal_reached=False, nonfinite_ticks=1, last_reason="nonfinite_state")
            save_trace(p / "control_trace.jsonl", rows)
            save_json(p / "run_status.json", status)
            result = audit_episode(p)
            self.assertTrue(result["audit_pass"])
            self.assertEqual(result["outcomes"]["nonfinite_ticks"], 1)
            self.assertIsNone(result["primary_forward_mse_m2_s2"])
            self.assertEqual(result["phases"]["recovery"]["numeric_valid_ticks"], 3)
            rows[-1]["velocity_body_post_mps"][0] = 0.3
            rows[-1]["finite"] = True
            rows[-1]["nonfinite_fields"] = []
            save_trace(p / "control_trace.jsonl", rows)
            status.update(goal_reached=True, nonfinite_ticks=0, last_reason="goal_reached")
            config["goal_x"] = 15.
            save_json(p / "run_status.json", status)
            save_json(p / "config.json", config)
            with self.assertRaisesRegex(ValueError, "goal claim contradicts"):
                audit_episode(p)

    def test_missing_promised_video_and_camera_gap_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arm"
            config, _, _, _ = fixture(p)
            config["render_video"] = True
            save_json(p / "config.json", config)
            with self.assertRaisesRegex(ValueError, "missing actual simulator video"):
                audit_episode(p)
            config["render_video"] = False
            save_json(p / "config.json", config)
            save_trace(p / "frames.jsonl", [{"step": 0, "detected": True, "collisions": 0}])
            with self.assertRaisesRegex(ValueError, "camera cadence/count"):
                audit_episode(p)

    def test_missing_scheduled_arm_is_retained_and_blocks_batch_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root / "a")
            arms = [{"id": "a", "directory": "a", "adapter": "none", "seed": 20261128, "fault_gain": 0.7},
                    {"id": "b", "directory": "b", "adapter": "heuristic_gate", "seed": 20261128, "fault_gain": 0.7}]
            batch_manifest(root / "execution_manifest.json", arms)
            result = audit_batch(root / "execution_manifest.json", root)
            self.assertFalse(result["audit_pass"])
            self.assertEqual(result["scheduled_episodes"], 2)
            self.assertEqual(result["valid_record_episodes"], 1)
            self.assertEqual(result["missing_or_invalid_episodes"], 1)
            self.assertEqual(len(result["episodes"]), 2)

    def test_explicit_repeats_are_not_counted_as_new_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root / "a")
            fixture(root / "b")
            arms = [{"id": "a", "directory": "a", "adapter": "none", "seed": 20261128,
                     "fault_gain": 0.7, "repetition": 0},
                    {"id": "b", "directory": "b", "adapter": "none", "seed": 20261128,
                     "fault_gain": 0.7, "repetition": 1}]
            batch_manifest(root / "execution_manifest.json", arms)
            result = audit_batch(root / "execution_manifest.json", root)
            self.assertTrue(result["audit_pass"])
            self.assertEqual(result["independent_seed_count"], 1)
            self.assertEqual(len(result["repeat_diagnostics"]), 1)
            self.assertEqual(len(result["paired_differences"]), 0)
            self.assertEqual(result["repeat_diagnostics"][0]["prefault_xy_separation_rms_m"], 0)


if __name__ == "__main__":
    unittest.main()
