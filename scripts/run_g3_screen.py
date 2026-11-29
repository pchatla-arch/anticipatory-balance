#!/usr/bin/env python3
"""Prepare or supervise the registered nine-episode G3 development screen.

`plan` is CPU-only. `launch` is an explicitly invoked RunPod operation: it
enrolls credentials in private files, starts a detached worker and a separate
pod-side monitor, publishes every episode, and requests provider stop. A
pod-side monitor cannot survive a host/network failure; the execution owner
must independently observe provider EXITED. No pod is created by this file.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
SCREEN_PLAN = ROOT / "docs/adaptive_execution/G3_INSTRUMENTED_SCREEN_20261128.json"
PLAN = Path(os.environ.get("G3_PLAN", str(SCREEN_PLAN)))   # --plan sets this before any use
FROZEN = ROOT / "docs/adaptive_execution/frozen/heuristic_d756c37.json"
OUTPUT = Path("/workspace/g3_screen_outputs")
RESERVE_SECONDS = 30 * 60
# Budget limits of the nine-episode screen; a plan with a "budget" block overrides them (see plan_budget).
MAX_SECONDS = 90 * 60
MAX_NEW_USD = 1.05
CUMULATIVE_CAP_USD = 4.44
CUMULATIVE_CAP_HOURS = 6.0
MAX_RATE = .69
AUTHORIZED_HARDWARE = {("SECURE", "NVIDIA RTX A6000")}
PUBLISH_PREFIX = "results/g3_screen_"
PUBLISH_TOTAL_MB = 300
EPISODE_SECONDS = (10 * 60, 8 * 60)   # first episode (includes compilation), later episodes
KNOWN_ADAPTERS = ("none", "heuristic_gate", "estimated_inverse")
COMMON_KEYS = ("steps", "dt", "depth_res", "capture_every", "goal_x", "obstacle_x", "fault_onset", "fault_return")


def plan_budget(plan):
    """Apply a plan's budget block (G3-B2 and later) to the module limits; the screen plan has none
    of these keys and keeps the original constants."""
    global MAX_SECONDS, MAX_NEW_USD, CUMULATIVE_CAP_USD, CUMULATIVE_CAP_HOURS, MAX_RATE
    global AUTHORIZED_HARDWARE, PUBLISH_PREFIX, EPISODE_SECONDS, PUBLISH_TOTAL_MB
    b = plan.get("budget", {})
    if "wall_ceiling_minutes" in b:
        MAX_SECONDS = int(b["wall_ceiling_minutes"]) * 60
    if "maximum_new_compute_usd" in b:
        MAX_NEW_USD = float(b["maximum_new_compute_usd"])
    if "cumulative_cap_usd" in b:
        CUMULATIVE_CAP_USD = float(b["cumulative_cap_usd"])
    if "cumulative_cap_hours" in b:
        CUMULATIVE_CAP_HOURS = float(b["cumulative_cap_hours"])
    if "maximum_hourly_usd" in b:
        MAX_RATE = float(b["maximum_hourly_usd"])
    if "authorized_hardware" in b:
        AUTHORIZED_HARDWARE = {tuple(x) for x in b["authorized_hardware"]}
    if "publish_prefix" in plan:
        PUBLISH_PREFIX = plan["publish_prefix"]
    if "publish_total_mb" in b:
        PUBLISH_TOTAL_MB = int(b["publish_total_mb"])
    if "episode_max_minutes" in b:
        first, later = b["episode_max_minutes"]
        EPISODE_SECONDS = (int(first) * 60, int(later) * 60)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


R = load_module("g3_supervisor_primitives", ROOT / "scripts/run_g1_pod_one_command.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex[:6])
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_git(argv, cwd=ROOT, env=None, timeout=90):
    result = subprocess.run(["git", *argv], cwd=cwd, env=env, timeout=timeout,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        # Credential helpers and URL rewrites can put secrets into stderr.
        raise RuntimeError("Git operation failed: " + argv[0]
                           + " (exit " + str(result.returncode) + ")")
    return result.stdout.decode(errors="replace").strip()


def validate_generic_plan(plan):
    """A registered multi-arm plan (G3-B2 and later): every arm fully specified, one physical task,
    frozen heuristic by hash, horizon at most 1600 ticks, fault window inside the horizon."""
    if not str(plan.get("protocol_id", "")).startswith("G3-") or plan.get("split") != "dev":
        raise ValueError("Unexpected registered protocol")
    arms = plan.get("arms", [])
    if not arms or len({a.get("id") for a in arms}) != len(arms):
        raise ValueError("Arms must be non-empty with unique ids")
    for a in arms:
        if a.get("adapter") not in KNOWN_ADAPTERS or not (0.5 <= float(a.get("fault_gain", -1)) <= 1.0):
            raise ValueError("Arm adapter or gain outside the registered range: " + str(a.get("id")))
        if not isinstance(a.get("seed"), int) or a.get("directory") != a.get("id"):
            raise ValueError("Arm seed or directory invalid: " + str(a.get("id")))
    common = plan.get("common", {})
    if set(common) != set(COMMON_KEYS):
        raise ValueError("Physical task keys differ from the registered set")
    if not (200 <= int(common["steps"]) <= 1600 and common["dt"] == .02 and common["depth_res"] == 96
            and common["capture_every"] == 5 and common["goal_x"] == 5.0 and common["obstacle_x"] == 2.8
            and 0 <= int(common["fault_onset"]) < int(common["fault_return"]) <= int(common["steps"])):
        raise ValueError("Physical task or windows outside the registered range")
    if sha256(FROZEN) != plan.get("heuristic_sha256"):
        raise ValueError("Frozen heuristic file changed")
    if plan.get("status") not in ("REGISTERED_NOT_EXECUTED",):
        raise ValueError("Plan status must be REGISTERED_NOT_EXECUTED at launch")
    plan_budget(plan)
    return plan


def validate_plan(plan):
    if plan.get("protocol_id") != "G3-INSTRUMENTED-SCREEN-20261128":
        return validate_generic_plan(plan)
    if plan.get("split") != "dev" or len(plan.get("arms", [])) != 9:
        raise ValueError("This entry is only the registered nine-episode dev screen")
    expected = [
        ("healthy_none", "none", 1.0),
        ("healthy_gate", "heuristic_gate", 1.0),
        ("moderate_none", "none", .7),
        ("moderate_gate", "heuristic_gate", .7),
        ("severe_none", "none", .55),
        ("severe_gate", "heuristic_gate", .55),
        ("severe_inverse", "estimated_inverse", .55),
        ("healthy_none_repeat", "none", 1.0),
        ("moderate_none_repeat", "none", .7),
    ]
    for arm, (name, method, gain) in zip(plan["arms"], expected):
        if (arm.get("id"), arm.get("adapter"), arm.get("fault_gain")) != (name, method, gain):
            raise ValueError("Arm order, gain or method differs from registration")
        if arm.get("seed") != 20261128 or arm.get("directory") != name:
            raise ValueError("Unexpected seed or output directory")
    common = plan.get("common", {})
    if common != {"steps": 1200, "dt": .02, "depth_res": 96,
                  "capture_every": 5, "goal_x": 5.0, "obstacle_x": 2.8,
                  "fault_onset": 200, "fault_return": 900}:
        raise ValueError("Physical task or metric windows differ from registration")
    if sha256(FROZEN) != plan.get("heuristic_sha256"):
        raise ValueError("Frozen heuristic file changed")
    return plan


def execution_manifest(plan, source_commit):
    manifest = dict(validate_plan(plan))
    manifest.update(source_commit=source_commit, plan_sha256=sha256(PLAN),
                    created_utc=now(), status="FROZEN_BEFORE_PHYSICS")
    return manifest


def episode_command(python, arm, common, out):
    command = [str(python), str(ROOT / "scripts/eval_g3_depth_actuator.py"),
               "--out", str(out), "--seed", str(arm["seed"]),
               "--adapter", arm["adapter"], "--fault-gain", str(arm["fault_gain"]),
               "--heuristic-json", str(FROZEN)]
    if arm.get("render_video", True):
        command.append("--render-video")
    for key in ("steps", "depth_res", "capture_every", "goal_x", "obstacle_x",
                "fault_onset", "fault_return"):
        command.extend(["--" + key.replace("_", "-"), str(common[key])])
    return command


def budget_deadline(started_epoch, current_epoch, rate, prior_usd, prior_hours):
    """Use the earliest bound; setup and stop reserve count against the budget."""
    if not all(math.isfinite(v) for v in (started_epoch, current_epoch, rate,
                                         prior_usd, prior_hours)):
        raise ValueError("Budget inputs must be finite")
    if not (0 < rate <= MAX_RATE and 0 <= prior_usd < CUMULATIVE_CAP_USD and 0 <= prior_hours < CUMULATIVE_CAP_HOURS):
        raise ValueError("Pod rate or cumulative budget outside the registered limits")
    seconds = min(MAX_SECONDS, (min(MAX_NEW_USD, CUMULATIVE_CAP_USD - prior_usd) / rate) * 3600,
                  (CUMULATIVE_CAP_HOURS - prior_hours) * 3600)
    # Provider latency is covered inside, rather than added to, these limits.
    deadline = started_epoch + seconds - 60
    if deadline - current_epoch < RESERVE_SECONDS + 10 * 60:
        raise ValueError("Insufficient time for setup/physics and publication reserve")
    return deadline


def process_start_ticks(pid):
    try:
        text = (Path("/proc") / str(pid) / "stat").read_text()
        fields = text[text.rfind(")") + 2:].split()
        return None if fields[0] == "Z" else int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def run_command(argv, log_path, deadline, env=None, maximum_seconds=None):
    remaining = deadline - RESERVE_SECONDS - time.time()
    if maximum_seconds is not None:
        remaining = min(remaining, maximum_seconds)
    if remaining <= 0:
        raise TimeoutError("Publication/shutdown reserve reached")
    with log_path.open("a") as log:
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=remaining)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise
    if code:
        raise RuntimeError("Stage command failed with exit " + str(code)
                           + "; retained " + log_path.name)


def publish(run, deadline):
    """Non-force cumulative publication, verified at the pushed commit.

    Copy only this run's data; source and unrelated results are never changed.
    A lock serializes the worker and its rescue monitor.
    """
    if deadline - time.time() < 90:
        raise TimeoutError("Too little reserve for publication")
    env = R.setup_askpass()
    with (run.parent / (run.name + ".publish.lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        checkout = run.parent / ("publisher_" + run.name)
        relative = PUBLISH_PREFIX + run.name
        if not checkout.exists():
            checked_git(["clone", "--depth", "1", "--filter=blob:none", "--sparse",
                         "--branch", R.RESULT_BRANCH, R.REPO_URL, str(checkout)], env=env)
            checked_git(["sparse-checkout", "set", relative], cwd=checkout, env=env)
        else:
            checked_git(["fetch", "origin", R.RESULT_BRANCH], cwd=checkout, env=env)
            checked_git(["rebase", "FETCH_HEAD"], cwd=checkout, env=env)
        destination = checkout / relative
        total_bytes = 0
        for path in sorted(run.rglob("*")):
            if path.is_symlink():
                raise RuntimeError("Symlink in result tree")
            if not path.is_file() or ".tmp." in path.name:
                continue
            size = path.stat().st_size
            total_bytes += size
            if size > 85 * 1024**2 or total_bytes > PUBLISH_TOTAL_MB * 1024**2:
                raise RuntimeError("Result-size publication guard; raw data retained")
            target = destination / path.relative_to(run)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        checked_git(["config", "user.name", "G1 Experiment Publisher"], cwd=checkout, env=env)
        checked_git(["config", "user.email", "g1-results@users.noreply.github.com"], cwd=checkout, env=env)
        checked_git(["add", "--", relative], cwd=checkout, env=env)
        if checked_git(["status", "--porcelain"], cwd=checkout, env=env):
            checked_git(["commit", "-m", "data: " + PUBLISH_PREFIX.split("/")[-1].rstrip("_") + " " + run.name], cwd=checkout, env=env)
        for attempt in range(3):
            try:
                checked_git(["push", "origin", "HEAD:refs/heads/" + R.RESULT_BRANCH], cwd=checkout, env=env)
                break
            except RuntimeError:
                if attempt == 2 or deadline - time.time() < 150:
                    raise
                checked_git(["fetch", "origin", R.RESULT_BRANCH], cwd=checkout, env=env)
                checked_git(["rebase", "FETCH_HEAD"], cwd=checkout, env=env)
        commit = checked_git(["rev-parse", "HEAD"], cwd=checkout, env=env)
        checked_git(["fetch", "origin", R.RESULT_BRANCH], cwd=checkout, env=env)
        checked_git(["merge-base", "--is-ancestor", commit, "FETCH_HEAD"], cwd=checkout, env=env)
        # Verify the exact immutable published manifest, not just branch existence.
        blob = checked_git(["show", commit + ":" + relative + "/execution_manifest.json"], cwd=checkout, env=env)
        if json.loads(blob) != json.loads((run / "execution_manifest.json").read_text()):
            raise RuntimeError("Published execution manifest readback mismatch")
        return commit


def worker(run, deadline):
    receipt = json.loads((run / "launch_receipt.json").read_text())
    pod_id = receipt["pod_id"]
    token = (R.SECRETS / "runpod").read_text().strip()
    manifest = json.loads((run / "execution_manifest.json").read_text())
    plan_budget(manifest)
    state = {"run_id": run.name, "stage": "preflight", "expected_episodes": len(manifest["arms"]),
             "completed_episodes": [], "attempted_episodes": [], "started_utc": now(),
             "source_commit": manifest["source_commit"], "split": "dev",
             "original_72_episode_study": "NOT_EXECUTED", "last_publication_sha": None}
    env = R.setup_askpass()
    try:
        # Do not begin even setup until the separate guard is installed. If
        # foreground enrollment disappears, this worker stops within ten seconds.
        ready_path = run / "monitor_ready.json"
        ready_limit = time.monotonic() + 10
        while not ready_path.is_file() and time.monotonic() < ready_limit:
            time.sleep(.1)
        if not ready_path.is_file():
            raise RuntimeError("Detached monitor enrollment did not complete")
        ready = json.loads(ready_path.read_text())
        if ready.get("worker_pid") != os.getpid() or process_start_ticks(ready.get("monitor_pid")) is None:
            raise RuntimeError("Detached monitor is not alive for this worker")
        pod = R.validate_pod(pod_id, token)
        if (pod["cloud"], pod["gpu"]["id"]) not in AUTHORIZED_HARDWARE:
            raise RuntimeError("Unexpected hardware for this plan")
        if checked_git(["rev-parse", "HEAD"]) != manifest["source_commit"]:
            raise RuntimeError("Source changed after registration")
        if checked_git(["status", "--porcelain", "--untracked-files=no"]):
            raise RuntimeError("Tracked source changed after registration")
        atomic_json(run / "screen_status.json", state)
        state["github_write_probe_sha"] = R.verify_git_write(env, deadline)
        state["last_publication_sha"] = publish(run, deadline)
        run_command(["bash", "scripts/bootstrap_fresh_pod.sh"], run / "bootstrap.log", deadline)
        # The raw-video audit needs the decoder as well as the encoder. Do this
        # before physics, rather than discover a missing ffprobe after an episode.
        try:
            ctypes.CDLL("libEGL.so.1")
            egl_available = True
        except OSError:
            egl_available = False
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe") or not egl_available:
            run_command(["apt-get", "update"], run / "video_dependencies.log", deadline,
                        maximum_seconds=180)
            run_command(["apt-get", "install", "-y", "--no-install-recommends",
                         "ffmpeg", "libegl1", "libgl1"],
                        run / "video_dependencies.log", deadline, maximum_seconds=180)
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise RuntimeError("ffmpeg and ffprobe required before physics")
        python = ROOT.parent / "mujoco_playground/rss2025/.venv/bin/python"
        env.update(PATH=str(python.parent) + os.pathsep + env.get("PATH", ""),
                   PYTHONPATH=str(ROOT), MUJOCO_GL="egl",
                   JAX_DEFAULT_MATMUL_PRECISION="highest", JAX_ENABLE_X64="false",
                   XLA_PYTHON_CLIENT_PREALLOCATE="false")
        run_command(["bash", "scripts/g1_demo_preflight.sh"], run / "preflight.log", deadline, env)
        # The test modules assert the registered nine-episode screen; run them against that plan
        # whatever plan this worker executes (the executed plan was validated at launch and its
        # hash is checked before every episode).
        test_env = dict(env, G3_PLAN=str(SCREEN_PLAN))
        for pattern in ("test_g3_single_causal_adapter.py", "test_g3_navigation_evidence.py",
                        "test_g3_instrumented_audit.py", "test_g3_screen.py",
                        "test_g3_screen_lifecycle.py"):
            run_command([str(python), "-m", "unittest", "discover", "-s", "tests",
                         "-p", pattern, "-v"], run / "new_tests.log", deadline, test_env)
        run_command([str(python), "-c",
                     "import jax,mujoco; assert jax.__version__=='0.12.0.1'; "
                     "assert mujoco.__version__=='3.16.0'; "
                     "assert jax.default_backend()=='gpu'; "
                     "print(jax.numpy.arange(16).sum().block_until_ready())"],
                    run / "cuda.log", deadline, env)
        if R.checkpoint_digest(ROOT / "checkpoints/nominal_s1/000202342400") != manifest["checkpoint_tree_sha256"]:
            raise RuntimeError("Checkpoint changed")
        # Start-pose guard (G3-B2 attempt 2): a seed whose randomized start faces away from the course
        # ends at tick 29 without physics. Refuse before the first episode rather than after 35 compiles.
        run_command([str(python), str(ROOT / "scripts/check_g3_start_poses.py"), "--plan", str(PLAN),
                     "--out", str(run / "start_poses.json")], run / "start_poses.log", deadline, env,
                    maximum_seconds=10 * 60)
        auditor = load_module("g3_independent_audit", ROOT / "scripts/audit_g3_instrumented.py")
        for arm in manifest["arms"]:
            # A failure/timeout in one valid physical episode is data, not an
            # excuse to omit its comparator. Software/audit/budget failures stop.
            if deadline - RESERVE_SECONDS - time.time() < EPISODE_SECONDS[1]:
                raise TimeoutError("No episode allowance before publication reserve; remaining arms unexecuted")
            if (checked_git(["rev-parse", "HEAD"]) != manifest["source_commit"]
                    or checked_git(["status", "--porcelain", "--untracked-files=no"])
                    or sha256(FROZEN) != manifest["heuristic_sha256"]
                    or sha256(PLAN) != manifest["plan_sha256"]):
                raise RuntimeError("Source, frozen heuristic or plan changed before episode")
            state.update(stage="episode", current_arm=arm["id"], heartbeat_utc=now())
            state["attempted_episodes"].append(arm["id"])
            atomic_json(run / "screen_status.json", state)
            episode = run / arm["directory"]
            run_command(episode_command(python, arm, manifest["common"], episode),
                        run / (arm["id"] + ".log"), deadline, env,
                        maximum_seconds=EPISODE_SECONDS[0] if not state["completed_episodes"] else EPISODE_SECONDS[1])
            report = auditor.audit_episode(episode, expected=arm,
                                           common=manifest["common"], pins=manifest,
                                           metrics=manifest["metrics"])
            atomic_json(run / (arm["id"] + "_audit.json"), report)
            if not report.get("audit_pass"):
                raise RuntimeError("Independent episode audit failed: " + arm["id"])
            state["completed_episodes"].append(arm["id"])
            atomic_json(run / "screen_status.json", state)
            state["last_publication_sha"] = publish(run, deadline)
            if not report.get("execution_complete"):
                raise RuntimeError("Incomplete episode evidence archived; stop remaining arms")
            if report.get("outcomes", {}).get("nonfinite_ticks", 0):
                raise RuntimeError("Nonfinite physics outcome archived; stop remaining arms")
        run_command([str(python), str(ROOT / "scripts/audit_g3_instrumented.py"),
                     "--manifest", str(run / "execution_manifest.json"),
                     "--results-root", str(run), "--out", str(run / "independent_audit.json")],
                    run / "audit.log", deadline, env)
        state["stage"] = "COMPLETED_DEVELOPMENT_SCREEN"   # name kept for the audit tooling; the manifest names the protocol
    except BaseException as exc:
        state.update(stage="FAILED_OR_PARTIAL", error_type=type(exc).__name__,
                     error=str(exc)[:500])
    finally:
        try:
            state["finished_utc"] = now()
            state["unexecuted_episodes"] = [a["id"] for a in manifest["arms"]
                                            if a["id"] not in state["completed_episodes"]]
            atomic_json(run / "screen_status.json", state)
            try:
                state["last_publication_sha"] = publish(run, deadline)
                atomic_json(run / "publication_receipt.json", {
                    "commit": state["last_publication_sha"], "verified_utc": now(),
                    "result_path": PUBLISH_PREFIX + run.name})
            except Exception as exc:
                atomic_json(run / "publication_failure.json", {"type": type(exc).__name__,
                                                               "message": str(exc)[:300]})
        finally:
            # Disk or publication failures must not bypass the provider stop.
            R.stop_pod(pod_id, token)
    return 0 if state["stage"] == "COMPLETED_DEVELOPMENT_SCREEN" else 1


def monitor(run, pid, start_ticks, deadline):
    receipt = json.loads((run / "launch_receipt.json").read_text())
    try:
        plan_budget(json.loads((run / "execution_manifest.json").read_text()))
    except (OSError, ValueError):
        pass
    token = (R.SECRETS / "runpod").read_text().strip()
    pod_id = receipt["pod_id"]
    while process_start_ticks(pid) == start_ticks and time.time() < deadline:
        try:
            atomic_json(run / "monitor_heartbeat.json", {"utc": now(), "worker_pid": pid,
                        "remaining_seconds": max(0, deadline - time.time())})
        except OSError:
            # A full disk is a reason to retain the stop guard, not terminate it.
            pass
        time.sleep(10)
    if time.time() < deadline:
        # Allow normal publication and provider stop; never wait for minutes.
        time.sleep(10)
    try:
        if R.runpod_request(pod_id, token).get("status") == "EXITED":
            return
    except Exception:
        pass
    # Rescue stopped writer before stopping a still-billable pod. A hard
    # deadline overrides rescue; completed episodes were published individually.
    if deadline - time.time() >= 120:
        try:
            publish(run, deadline)
        except Exception:
            pass
    R.stop_pod(pod_id, token)


def launch(args):
    plan = validate_plan(json.loads(PLAN.read_text()))
    receipt = json.loads(args.billing_receipt.read_text())
    observed = datetime.fromisoformat(receipt["observed_utc"].replace("Z", "+00:00")).timestamp()
    if not 0 <= time.time() - observed <= 24 * 3600:
        raise ValueError("Billing receipt must be refreshed within 24 hours of launch")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    R.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "launch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = OUTPUT / "active.json"
        if active.exists():
            old = json.loads(active.read_text())
            if process_start_ticks(old["pid"]) == old["start_ticks"]:
                raise RuntimeError("An instrumented G3 worker already owns this pod")
        token = R.ask_secret("RUNPOD_API_KEY", R.SECRETS / "runpod")
        pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
        if not pod_id and sys.stdin.isatty():
            pod_id = input("RunPod pod ID: ").strip()
        if not pod_id:
            raise ValueError("RUNPOD_POD_ID required")
        process = None
        ticks = None
        try:
            pod = R.validate_pod(pod_id, token)
            if (pod["cloud"], pod["gpu"]["id"]) not in AUTHORIZED_HARDWARE:
                raise RuntimeError("Pod hardware is not authorized for this plan (screen: Secure RTX A6000 only): "
                                   + str((pod["cloud"], pod["gpu"]["id"])))
            deadline = budget_deadline(R.started_epoch(pod), time.time(), float(pod["cost"]),
                                       float(receipt["prior_gpu_compute_usd_upper_bound"]),
                                       float(receipt["prior_gpu_hours_upper_bound"]))
            ownership = R.verify_no_competing_pod(pod_id, token)
            R.ask_secret("GH_TOKEN", R.SECRETS / "github")
            if checked_git(["status", "--porcelain", "--untracked-files=no"]):
                raise RuntimeError("Source must be committed before launch")
            source = checked_git(["rev-parse", "HEAD"])
            manifest = execution_manifest(plan, source)
            run = OUTPUT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6])
            run.mkdir()
            atomic_json(run / "execution_manifest.json", manifest)
            atomic_json(run / "billing_receipt.json", receipt)
            atomic_json(run / "launch_receipt.json", {
                "pod_id": pod_id, "started_at": pod["startedAt"], "rate_usd_per_hour": pod["cost"],
                "deadline_epoch": deadline, "ownership": ownership, "started_utc": now(),
                "stop_mechanism": "detached pod-side monitor plus external operator readback"})
            child_env = os.environ.copy()
            child_env.pop("RUNPOD_API_KEY", None)
            child_env.pop("GH_TOKEN", None)
            with (run.parent / (run.name + "_worker.log")).open("a") as log:
                process = subprocess.Popen([sys.executable, __file__, "worker", "--out", str(run),
                                            "--deadline", str(deadline)], cwd=ROOT, env=child_env,
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, close_fds=True)
            ticks = process_start_ticks(process.pid)
            if ticks is None:
                raise RuntimeError("Detached worker did not remain alive")
            with (run.parent / (run.name + "_monitor.log")).open("a") as log:
                guard = subprocess.Popen([sys.executable, __file__, "monitor", "--out", str(run),
                                          "--pid", str(process.pid), "--start-ticks", str(ticks),
                                          "--deadline", str(deadline)], cwd=ROOT, env=child_env,
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True, close_fds=True)
            if process_start_ticks(guard.pid) is None:
                raise RuntimeError("Pod-side monitor did not remain alive")
            atomic_json(active, {"pid": process.pid, "start_ticks": ticks, "run": str(run)})
            atomic_json(run / "monitor_ready.json", {"worker_pid": process.pid,
                        "monitor_pid": guard.pid, "ready_utc": now()})
            print(json.dumps({"run": str(run), "worker_pid": process.pid,
                              "monitor_pid": guard.pid, "deadline_epoch": deadline,
                              "note": "External operator must confirm provider EXITED"}, indent=2))
        except BaseException:
            # Failed guard enrollment must not leave this exact owned worker
            # computing while a provider stop is delayed or unavailable.
            if process is not None and ticks is not None and process_start_ticks(process.pid) == ticks:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            R.stop_pod(pod_id, token)
            raise


def abort(args):
    """Stop the active run's worker and monitor. The pod keeps running unless --stop-pod is given, so a
    corrected plan can be relaunched on it. Writes abort_receipt.json into the run directory."""
    active = OUTPUT / "active.json"
    if not active.exists():
        raise RuntimeError("No active run recorded under " + str(OUTPUT))
    record = json.loads(active.read_text())
    run = Path(record["run"])
    ready = json.loads((run / "monitor_ready.json").read_text()) if (run / "monitor_ready.json").is_file() else {}
    pids = [ready.get("monitor_pid"), record.get("pid")]
    killed = []
    for pid in [p for p in pids if p]:
        try:
            os.killpg(int(pid), signal.SIGTERM)
            killed.append(int(pid))
        except ProcessLookupError:
            try:
                os.kill(int(pid), signal.SIGTERM)
                killed.append(int(pid))
            except ProcessLookupError:
                pass
    time.sleep(3)
    for pid in killed:
        if process_start_ticks(pid) is not None:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    atomic_json(run / "abort_receipt.json", {"aborted_utc": now(), "killed_pids": killed,
                                             "reason": args.reason, "pod_stopped_by_abort": bool(args.stop_pod)})
    if args.stop_pod:
        receipt = json.loads((run / "launch_receipt.json").read_text())
        R.stop_pod(receipt["pod_id"], (R.SECRETS / "runpod").read_text().strip())
    print(json.dumps({"run": str(run), "killed_pids": killed, "pod_stopped": bool(args.stop_pod),
                      "note": "episodes already published stay on the results branch; relaunch creates a new run"}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    stop = sub.add_parser("abort", help="stop the active run's worker and monitor (pod keeps running unless --stop-pod)")
    stop.add_argument("--reason", default="operator abort")
    stop.add_argument("--stop-pod", action="store_true")
    prep = sub.add_parser("plan", help="CPU-only validation and command preview")
    prep.add_argument("--out", type=Path)
    prep.add_argument("--plan", type=Path, default=None, help="registered plan JSON (default: the nine-episode screen)")
    start = sub.add_parser("launch", help="Run only on the explicitly scheduled pod")
    start.add_argument("--billing-receipt", type=Path, required=True)
    start.add_argument("--plan", type=Path, default=None, help="registered plan JSON (default: the nine-episode screen)")
    for name in ("worker", "monitor"):
        child = sub.add_parser(name)
        child.add_argument("--out", type=Path, required=True)
        child.add_argument("--deadline", type=float, required=True)
        if name == "monitor":
            child.add_argument("--pid", type=int, required=True)
            child.add_argument("--start-ticks", type=int, required=True)
    args = parser.parse_args(argv)
    global PLAN
    if getattr(args, "plan", None):
        PLAN = args.plan.resolve()
        os.environ["G3_PLAN"] = str(PLAN)   # the detached worker and monitor re-read the same plan
    if args.mode == "plan":
        plan = validate_plan(json.loads(PLAN.read_text()))
        preview = execution_manifest(plan, checked_git(["rev-parse", "HEAD"]))
        preview["status"] = "PREVIEW_ONLY_NOT_AN_EXECUTION_RECEIPT"
        preview["commands"] = [episode_command("python", a, plan["common"], Path("RUN_DIR") / a["directory"])
                               for a in plan["arms"]]
        if args.out:
            atomic_json(args.out, preview)
        print(json.dumps(preview, indent=2))
        return 0
    if args.mode == "abort":
        abort(args)
        return 0
    if args.mode == "launch":
        launch(args)
    elif args.mode == "worker":
        return worker(args.out, args.deadline)
    else:
        monitor(args.out, args.pid, args.start_ticks, args.deadline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
