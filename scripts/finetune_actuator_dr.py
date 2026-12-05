#!/usr/bin/env python3
# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""PPO fine-tuning of the frozen walker with actuator-gain domain randomization (design option D1).

Continues Brax PPO from the committed nominal_s1 checkpoint on G1ActuatorDR: the nominal
G1Impact walking task where, on a random fraction of episodes, the twelve leg servos lose gain
(multiplier g ~ U(g_min, 1)) from a random onset step in the first `onset_max` steps for the
rest of the episode. Nothing else changes: same rewards, same observation (the policy still has
no gain input), same projectile disturbance, same domain randomization. A staged curriculum is
three runs with g_min = 0.85, 0.70, 0.55, each restoring the previous checkpoint.

The script wraps Playground's stock learning/train_jax_ppo.py exactly as train_skill.py does,
writes a manifest before physics, enforces a wall-clock ceiling, and supports a CPU dry run.

CPU dry run (checks env, fault sampling, restore, one update, checkpoint save; a few minutes):
  JAX_PLATFORMS=cpu python scripts/finetune_actuator_dr.py --dry_run \
      --load_checkpoint_path checkpoints/nominal_s1 --logdir logs/finetune_dr_dryrun

Pod, stage 1 of 3 (then stage 2 restores logs/finetune_dr_085/<run>/checkpoints, and so on):
  python scripts/finetune_actuator_dr.py --impl warp --domain_randomization \
      --load_checkpoint_path checkpoints/nominal_s1 --dr_g_min 0.85 \
      --num_timesteps 20000000 --num_envs 2048 --seed 1 --use_tb \
      --logdir logs/finetune_dr_085 --num_videos 0 --max_minutes 60

Evaluation of a stage's checkpoint on the paired bench (CPU, identical protocol to the paper):
  JAX_PLATFORMS=cpu python scripts/eval_adaptive_bench.py --checkpoint logs/finetune_dr_055/<run>/checkpoints/<step> ...

Memory walker (path 1b of the v2 proposal): the policy sees the last K observation frames.
The input size changes, so it trains from scratch; two stages, the second restoring the first:
  python scripts/finetune_actuator_dr.py --impl warp --domain_randomization --history_len 5 \
      --dr_g_min 0.85 --num_timesteps 100000000 --num_envs 4096 --seed 1 --use_tb \
      --logdir logs/memory_dr_085 --num_videos 0 --max_minutes 90
  python scripts/finetune_actuator_dr.py --impl warp --domain_randomization --history_len 5 \
      --load_checkpoint_path $(ls -d logs/memory_dr_085/G1ActuatorDR-*/checkpoints | tail -1) \
      --dr_g_min 0.55 --num_timesteps 100000000 --num_envs 4096 --seed 1 --use_tb \
      --logdir logs/memory_dr_055 --num_videos 0 --max_minutes 90
Bench it with: eval_adaptive_bench.py --history-len 5 --checkpoint checkpoints/memory_dr_055 ...
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import jax
import jax.numpy as jp
import numpy as np
from absl import app, flags
from ml_collections import config_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# brax 0.14.2 still calls jax.device_put_replicated / device_put_sharded, which JAX 0.12
# removed. Provide the drop-in replacements from JAX's own migration guide (as train_skill.py).
if not hasattr(jax, "device_put_replicated"):
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _device_put_sharded(shards, devices):
        mesh = jax.make_mesh((len(devices),), ("i",), devices=devices)
        stacked = jax.tree_util.tree_map(lambda *xs: jax.numpy.stack(xs), *shards)
        return jax.device_put(stacked, NamedSharding(mesh, P("i")))

    def _device_put_replicated(x, devices):
        return _device_put_sharded([x] * len(devices), devices)

    jax.device_put_replicated = _device_put_replicated
    jax.device_put_sharded = _device_put_sharded

import mujoco_playground  # noqa: E402
from mujoco_playground._src import locomotion  # noqa: E402
from mujoco_playground.config import locomotion_params  # noqa: E402

from foresight.adaptive.actuator_env import AdaptiveJoystick  # noqa: E402
from foresight.envs.g1_impact import randomize as fs_randomize  # noqa: E402
from foresight.envs.g1_impact.impact_joystick import default_config  # noqa: E402

ENV_NAME = "G1ActuatorDR"


def dr_config() -> config_dict.ConfigDict:
    cfg = default_config()
    cfg.actuator_dr = config_dict.create(
        g_min=0.85,        # lower end of the per-episode leg-gain multiplier
        prob=0.5,          # fraction of episodes with a fault
        onset_max=100,     # onset uniform in [0, onset_max] control steps
    )
    return cfg


class ActuatorDRJoystick(AdaptiveJoystick):
    """Nominal walking with a per-episode leg-gain fault drawn from the curriculum range."""

    def __init__(self, task="flat_terrain", config=None, config_overrides=None, scene_dir=None):
        super().__init__(task, dr_config() if config is None else config, config_overrides, scene_dir)
        self._leg_mask_jp = jp.asarray(self.leg_actuator_mask, bool)

    def _sample_fault(self, key):
        dr = self._config.actuator_dr
        k_fault, k_gain, k_onset = jax.random.split(key, 3)
        faulty = jax.random.uniform(k_fault) < float(dr.prob)
        g = jax.random.uniform(k_gain, minval=float(dr.g_min), maxval=1.0)
        gain = jp.where(self._leg_mask_jp & faulty, g, 1.0).astype(jp.float32)
        onset = jax.random.randint(k_onset, (), 0, int(dr.onset_max) + 1).astype(jp.int32)
        return gain, onset

    def reset(self, rng):
        rng, k = jax.random.split(rng)
        state = super().reset(rng)
        gain, onset = self._sample_fault(k)
        info = dict(state.info)
        info["adaptive_gain"] = gain
        info["adaptive_onset_step"] = onset
        return state.replace(info=info)

    def step(self, state, action):
        info = dict(state.info)
        # Playground's autoreset restores physics but keeps info: redraw the fault at every
        # episode start (the same pattern the projectile scenario uses).
        if "steps" in info:
            new_ep = info["steps"] == 0
            info["rng"], k = jax.random.split(info["rng"])
            gain, onset = self._sample_fault(k)
            info["adaptive_gain"] = jp.where(new_ep, gain, info["adaptive_gain"])
            info["adaptive_onset_step"] = jp.where(new_ep, onset, info["adaptive_onset_step"])
            state = state.replace(info=info)
        return super().step(state, action)


def register():
    if ENV_NAME not in locomotion._envs:
        locomotion.register_environment(ENV_NAME, ActuatorDRJoystick, dr_config)
        env = ActuatorDRJoystick()
        torso = env._mj_model.body("torso_link").id
        locomotion._randomizer[ENV_NAME] = fs_randomize.make_domain_randomizer(
            torso_body_id=torso, proj_body_id=env._proj_body,
            mass_range=tuple(dr_config().impact.mass_range))
    return ENV_NAME


register()

_PG = os.path.dirname(os.path.dirname(os.path.abspath(mujoco_playground.__file__)))
sys.path.insert(0, os.path.join(_PG, "learning"))

_orig_cfg = locomotion_params.brax_ppo_config


def _cfg(env_name, impl=None):
    if env_name == ENV_NAME:
        cfg = _orig_cfg("G1JoystickFlatTerrain", impl)
        cfg.episode_length = dr_config().episode_length
        return cfg
    return _orig_cfg(env_name, impl)


locomotion_params.brax_ppo_config = _cfg

import train_jax_ppo  # noqa: E402  (Playground's script; flags are defined at import)

_DR_G_MIN = flags.DEFINE_float("dr_g_min", 0.85, "Lower end of the leg-gain multiplier range.")
_DR_PROB = flags.DEFINE_float("dr_prob", 0.5, "Fraction of episodes with a fault.")
_DR_ONSET_MAX = flags.DEFINE_integer("dr_onset_max", 100, "Latest onset step of the fault.")
_HISTORY = flags.DEFINE_integer("history_len", 1, "Observation frames stacked for the policy (memory walker, path 1b); "
                                "1 = the nominal walker. A value > 1 changes the input size, so train from scratch "
                                "(no --load_checkpoint_path) or restore a checkpoint of the same history length.")
_DRY_RUN = flags.DEFINE_boolean("dry_run", False, "Tiny CPU run: 8 envs, 512 steps, one update.")
_MAX_MINUTES = flags.DEFINE_float("max_minutes", 60.0, "Wall-clock ceiling; the process exits at it.")


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main(argv):
    F = flags.FLAGS
    F.env_name = ENV_NAME
    ov = json.loads(F.playground_config_overrides or "{}")
    ov.update({"actuator_dr.g_min": _DR_G_MIN.value, "actuator_dr.prob": _DR_PROB.value,
               "actuator_dr.onset_max": _DR_ONSET_MAX.value, "history_len": _HISTORY.value})
    F.playground_config_overrides = json.dumps(ov)
    if _DRY_RUN.value:
        # Playground's script applies a flag only when it is "present": parse() marks it so.
        for name, value in (("num_envs", "8"), ("num_eval_envs", "8"), ("num_timesteps", "512"), ("num_evals", "1"),
                            ("unroll_length", "8"), ("num_minibatches", "2"), ("batch_size", "8"),
                            ("num_videos", "0"), ("run_evals", "false")):
            F[name].parse(value)
    if not F.logdir:
        raise SystemExit("--logdir is required")
    os.makedirs(F.logdir, exist_ok=True)
    manifest = {
        "experiment": "D1 PPO fine-tuning with actuator-gain domain randomization",
        "env": ENV_NAME, "actuator_dr": {"g_min": _DR_G_MIN.value, "prob": _DR_PROB.value, "onset_max": _DR_ONSET_MAX.value},
        "history_len": _HISTORY.value,
        "load_checkpoint_path": F.load_checkpoint_path, "num_timesteps": F.num_timesteps, "num_envs": F.num_envs,
        "seed": F.seed, "impl": F.impl, "domain_randomization": F.domain_randomization, "dry_run": _DRY_RUN.value,
        "max_minutes": _MAX_MINUTES.value, "source_commit": git_rev(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {"jax": jax.__version__, "mujoco_playground": getattr(mujoco_playground, "__version__", "rss2025")},
        "devices": [str(d) for d in jax.devices()],
    }
    with open(os.path.join(F.logdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("manifest written:", json.dumps(manifest))

    def ceiling():
        time.sleep(_MAX_MINUTES.value * 60)
        print(f"wall-clock ceiling of {_MAX_MINUTES.value} min reached; exiting (last saved checkpoint stands)", flush=True)
        os._exit(3)

    threading.Thread(target=ceiling, daemon=True).start()
    try:
        train_jax_ppo.main(argv)
    except ZeroDivisionError:
        if F.num_videos == 0:
            print("Training and checkpoints complete; skipped the video rollout (--num_videos 0).")
        else:
            raise


if __name__ == "__main__":
    app.run(main)
