"""Detached screen failure-path checks with fake provider/processes only."""
from contextlib import ExitStack
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("screen_lifecycle_under_test", ROOT / "scripts/run_g3_screen.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


class ScreenLifecycleTests(unittest.TestCase):
    def fixture(self, root):
        receipt = root / "billing.json"
        receipt.write_text(json.dumps({
            "observed_utc": datetime.now(timezone.utc).isoformat(),
            "prior_gpu_compute_usd_upper_bound": 3.0,
            "prior_gpu_hours_upper_bound": 4.0,
        }))
        secret = root / "secrets"
        secret.mkdir()
        (secret / "runpod").write_text("fixture-token")
        pod = {"id": "fixture-pod", "cloud": "SECURE", "cost": .69,
               "gpu": {"id": "NVIDIA RTX A6000", "count": 1},
               "startedAt": datetime.now(timezone.utc).isoformat()}
        return SimpleNamespace(billing_receipt=receipt), secret, pod

    def launch_patches(self, stack, root, secret, pod):
        stack.enter_context(patch.object(screen, "OUTPUT", root / "outputs"))
        stack.enter_context(patch.object(screen.R, "OUTPUT_ROOT", root / "old_outputs"))
        stack.enter_context(patch.object(screen.R, "SECRETS", secret))
        stack.enter_context(patch.dict(os.environ, {"RUNPOD_POD_ID": "fixture-pod"}))
        stack.enter_context(patch.object(screen.R, "ask_secret", return_value="fixture-token"))
        stack.enter_context(patch.object(screen.R, "validate_pod", return_value=pod))
        stack.enter_context(patch.object(screen.R, "verify_no_competing_pod", return_value="API_VERIFIED"))
        stack.enter_context(patch.object(screen, "checked_git", side_effect=
                                        lambda args, **kwargs: "a" * 40 if args[0] == "rev-parse" else ""))

    def test_unsupported_provider_configuration_stops_before_spawn(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            args, secret, pod = self.fixture(root)
            pod["gpu"]["id"] = "NVIDIA RTX 6000 Ada Generation"
            self.launch_patches(stack, root, secret, pod)
            stop = stack.enter_context(patch.object(screen.R, "stop_pod", return_value=True))
            spawn = stack.enter_context(patch.object(screen.subprocess, "Popen"))
            with self.assertRaisesRegex(RuntimeError, "Secure RTX A6000"):
                screen.launch(args)
            spawn.assert_not_called()
            stop.assert_called_once_with("fixture-pod", "fixture-token")

    def test_failed_monitor_installation_terminates_owned_worker_and_stops_pod(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            args, secret, pod = self.fixture(root)
            self.launch_patches(stack, root, secret, pod)
            stop = stack.enter_context(patch.object(screen.R, "stop_pod", return_value=True))
            kill = stack.enter_context(patch.object(screen.os, "killpg"))
            stack.enter_context(patch.object(screen, "process_start_ticks", return_value=987))
            stack.enter_context(patch.object(screen.subprocess, "Popen", side_effect=[
                SimpleNamespace(pid=12345), OSError("monitor could not start")]))
            with self.assertRaisesRegex(OSError, "monitor could not start"):
                screen.launch(args)
            self.assertTrue(kill.called, "already detached worker must be cancelled if guard setup fails")
            self.assertEqual(kill.call_args.args[0], 12345)
            stop.assert_called_once_with("fixture-pod", "fixture-token")

    def test_monitor_stops_even_when_rescue_publication_fails(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            _, secret, _ = self.fixture(root)
            run = root / "run"
            run.mkdir()
            (run / "launch_receipt.json").write_text('{"pod_id":"fixture-pod"}')
            stack.enter_context(patch.object(screen.R, "SECRETS", secret))
            stack.enter_context(patch.object(screen, "process_start_ticks", return_value=None))
            stack.enter_context(patch.object(screen.time, "sleep"))
            stack.enter_context(patch.object(screen.time, "time", return_value=1000))
            stack.enter_context(patch.object(screen.R, "runpod_request", return_value={"status": "RUNNING"}))
            stack.enter_context(patch.object(screen, "publish", side_effect=OSError("transport failed")))
            stop = stack.enter_context(patch.object(screen.R, "stop_pod", return_value=True))
            screen.monitor(run, 12345, 987, 2000)
            stop.assert_called_once_with("fixture-pod", "fixture-token")

    def test_worker_always_requests_stop_when_status_storage_fails(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            _, secret, pod = self.fixture(root)
            run = root / "run"
            run.mkdir()
            (run / "launch_receipt.json").write_text('{"pod_id":"fixture-pod"}')
            manifest = json.loads(screen.PLAN.read_text())
            manifest["source_commit"] = "a" * 40
            (run / "execution_manifest.json").write_text(json.dumps(manifest))
            (run / "monitor_ready.json").write_text(json.dumps(
                {"worker_pid": os.getpid(), "monitor_pid": 12345}))
            stack.enter_context(patch.object(screen.R, "SECRETS", secret))
            stack.enter_context(patch.object(screen, "process_start_ticks", return_value=987))
            stack.enter_context(patch.object(screen.R, "setup_askpass", return_value={}))
            stack.enter_context(patch.object(screen.R, "validate_pod", return_value=pod))
            stack.enter_context(patch.object(screen, "checked_git", return_value="wrong-source"))
            stack.enter_context(patch.object(screen, "atomic_json", side_effect=OSError("disk full")))
            stack.enter_context(patch.object(screen, "publish", side_effect=OSError("disk full")))
            stop = stack.enter_context(patch.object(screen.R, "stop_pod", return_value=True))
            try:
                screen.worker(run, 2000)
            except OSError:
                pass  # Failure reporting may itself be impossible; provider stop must still run.
            stop.assert_called_once_with("fixture-pod", "fixture-token")


if __name__ == "__main__":
    unittest.main()
