# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""G1 joystick locomotion with an approaching projectile (the 'Foresight' impact scenario).

Subclasses Playground's rss2025 G1 Joystick env. Adds:
  * a free, gravity-compensated projectile parked far away, launched toward the pelvis so
    that it arrives at a sampled *hit time* (so every episode keeps a recovery window);
  * a random lateral miss offset (a configurable fraction of episodes are near-misses);
  * per-episode projectile speed and (per-lane, via domain randomization) mass;
  * privileged object state in info (for the perception noise model outside the env);
  * contact detection via the projectile <-> body contact-found sensors;
  * a terminal reason that agrees with the parent env's termination;
  * a second skill, BRACE (config.skill = "brace"): zero velocity command, lower CoM,
    wider stance, both feet down;
  * an external mode switch info["brace_active"]: when True the velocity command seen by
    the policy and the reward is zero (the decision layer flips it; the env never does).

Evaluation can override the launch with one fixed world-coordinate position/velocity
shared across policy conditions. Set proj_fixed_trajectory and both proj_fixed_launch_*
fields after reset. Set proj_enabled=False before launch for a no-projectile control;
this preserves the nominal arrival time used by the decision rule.

Scenario parameters vs measured outcomes (keep these apart in the analysis):
  scenario : proj_mass, proj_speed, proj_momentum (= m*v, the incoming momentum, NOT the
             transferred impulse), proj_is_miss (sampled path category), t_hit_nominal
             (straight-line arrival time), launch step/pos/vel
  outcome  : proj_launched, impact_contact (sensor detected), contact_step, fell,
             fell_before_launch, terminated, term_reason, term_step

Episode-reset semantics: Playground's autoreset wrapper restores physics but keeps info,
so latched flags would survive into the next episode. We therefore resample the scenario
and clear the latches whenever the wrapper's step counter reads zero (start of episode).

Playground's own velocity-kick pushes are disabled (push_config.enable=False), so the
projectile is the only disturbance.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import joystick as g1_joystick

from foresight.envs.g1_impact.parent_shim import JoystickRobotSliced

from foresight.envs.g1_impact import scene as impact_scene

TERM_NONE = 0          # episode still running / reached horizon upright
TERM_PARENT = 1        # Playground termination: torso inverted, self-contact, or NaN
TERM_TILT = 2          # sustained torso tilt (up-vector < 0.5 for >= 10 control steps)


def default_config() -> config_dict.ConfigDict:
  cfg = g1_joystick.default_config()
  cfg.episode_length = 300            # 6 s at 50 Hz
  cfg.push_config.enable = False      # projectile is the only disturbance
  # Constraint buffers: Playground sized njmax for its own pairs; add room for the
  # projectile's 5 condim-3 pairs (4 rows each) plus margin.
  cfg.njmax = 29 * 2 + 8 * 4 + 5 * 4 + 32
  cfg.naconmax = 8 * 8192 * 2
  cfg.impact = config_dict.create(
      mass_range=[1.0, 8.0],          # kg (per lane, via domain randomization)
      speed_range=[1.0, 4.0],         # m/s (per episode)
      range_dist=[2.0, 4.0],          # launch distance from pelvis, m
      height_range=[0.6, 1.1],        # launch height, m
      hit_time_range=[1.5, 3.5],      # nominal arrival time after episode start, s
      min_launch_time=0.3,            # never launch earlier than this, s
      miss_fraction=0.3,              # P(near-miss)
      miss_offset_range=[0.4, 0.8],   # lateral miss distance, m
      proj_radius=0.15,
      reset_perturb=1.0,              # 0.0 = deterministic initial pose (eval, smoke test)
      hold_base=False,                # True: pin the floating base (contact smoke test only)
      resample_on_autoreset=True,     # resample the scenario at every episode start
      aim_lead=True,                  # aim at pelvis + base velocity * flight time
      aim_height=0.25,                # m above the pelvis at arrival
      azimuth_range_deg=180.0,        # launch direction within +-this of the pelvis heading
                                      # (180 = any direction; 60 = inside a 120-deg camera FOV)
  )
  cfg.skill = "nominal"               # "nominal" (walk) or "brace"
  cfg.brace = config_dict.create(
      base_height_target=0.65,        # m; nominal keyframe pelvis height is 0.755
      feet_sep_target=0.35,           # m between foot sites (nominal stance ~0.2)
      # BRACE v2: the frozen walker controls the first handover_time seconds of each episode
      # so BRACE learns to take over from walking states. "" disables the handover.
      handover_checkpoint="",
      handover_time_range=[0.0, 2.0],
  )
  # Extra reward terms (zero weight for the nominal skill; metrics need the keys).
  cfg.reward_config.scales.feet_separation = 0.0
  cfg.reward_config.scales.feet_contact = 0.0
  return cfg


def brace_config() -> config_dict.ConfigDict:
  """Reward for the BRACE skill: stand still, low, wide, both feet down, survive hits."""
  cfg = default_config()
  cfg.skill = "brace"
  s = cfg.reward_config.scales
  s.tracking_lin_vel = 1.0      # command is zero -> rewards standing still
  s.tracking_ang_vel = 0.5
  s.feet_air_time = 0.0
  s.feet_phase = 0.0
  s.stand_still = 0.0           # would pull toward the default (tall, narrow) pose
  s.pose = 0.0
  s.joint_deviation_knee = 0.0
  s.joint_deviation_hip = 0.0
  s.base_height = -10.0
  s.feet_separation = -5.0
  # Impacts during BRACE training come from the regime where the walker fails 5-95%.
  cfg.impact.mass_range = [4.0, 16.0]
  cfg.impact.speed_range = [3.0, 8.0]
  cfg.impact.hit_time_range = [2.5, 4.0]   # after the handover window
  s.feet_contact = 0.5
  s.orientation = -2.0
  s.action_rate = -0.1
  s.torques = -1e-4
  cfg.reward_config.base_height_target = cfg.brace.base_height_target
  return cfg


def aware_config() -> config_dict.ConfigDict:
  """E14 baseline: the walker itself sees delayed, noisy detections of the object (the same
  observation model the decision layer gets) and must learn whatever anticipation it can,
  end to end, with impacts from the heavy regime during training. Walking reward unchanged;
  failure is penalised only through termination, as for every other skill."""
  cfg = default_config()
  cfg.skill = "aware"
  cfg.impact.mass_range = [4.0, 16.0]
  cfg.impact.speed_range = [3.0, 8.0]
  cfg.impact.range_dist = [3.0, 5.0]
  cfg.impact.azimuth_range_deg = 60.0
  cfg.aware = config_dict.create(
      period=5, latency=5, sigma0=0.03, sigma1=0.02, fov_deg=120.0, miss_prob=0.05,
      max_range=6.0, stale_s=1.0,
  )
  return cfg


AWARE_OBS = 5   # [valid, rel x, rel y, rel z (heading frame, m), age (s)]


class ImpactJoystick(JoystickRobotSliced):
  """Joystick env + launched projectile (+ optional BRACE skill reward, + optional object obs)."""

  def __init__(
      self,
      task: str = "flat_terrain",
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
      scene_dir: Optional[Path] = None,
  ):
    if task != "flat_terrain":
      raise NotImplementedError("impact scenario is flat-terrain only for now")
    scene_dir = Path(scene_dir or tempfile.mkdtemp(prefix="foresight_scene_"))
    scene_path, _ = impact_scene.build_scene(
        scene_dir, proj_radius=config.impact.proj_radius
    )
    # Bypass Joystick.__init__ (which hardcodes Playground's scene) and call G1Env directly.
    g1_joystick.g1_base.G1Env.__init__(
        self, xml_path=str(scene_path), config=config, config_overrides=config_overrides
    )
    self._post_init()
    m = self._mj_model
    self._proj_body = m.body("projectile").id
    self._proj_qpos_adr = m.joint("projectile_free").qposadr[0]
    self._proj_qvel_adr = m.joint("projectile_free").dofadr[0]
    self._pelvis_body = m.body("pelvis").id
    self._impact_found_adrs = [
        m.sensor_adr[m.sensor(n).id]
        for n in ("proj_torso_found", "proj_pelvis_found",
                  "proj_lthigh_found", "proj_rthigh_found")
    ]
    self._is_brace = self._config.skill == "brace"
    self._is_aware = self._config.skill == "aware"
    if self._is_aware:
      from foresight.perception import detections as _D
      a = self._config.aware
      self._det_cfg = _D.DetectorConfig(period=int(a.period), latency=int(a.latency), sigma0=float(a.sigma0),
                                        sigma1=float(a.sigma1), fov_deg=float(a.fov_deg),
                                        miss_prob=float(a.miss_prob), max_range=float(a.max_range))
      self._det_mod = _D
    self._handover_policy = None
    hc = self._config.brace.handover_checkpoint if self._is_brace else ""
    if hc:
      from foresight.eval.rollout import load_policy   # lazy: avoids a brax import for nominal
      self._handover_policy = load_policy(hc)

  # ---- helpers -----------------------------------------------------------------
  def _proj_pos(self, data: mjx.Data) -> jax.Array:
    return data.qpos[self._proj_qpos_adr : self._proj_qpos_adr + 3]

  def _proj_vel(self, data: mjx.Data) -> jax.Array:
    return data.qvel[self._proj_qvel_adr : self._proj_qvel_adr + 3]

  def _pelvis_pos(self, data: mjx.Data) -> jax.Array:
    return data.xpos[self._pelvis_body]

  def sample_command(self, rng: jax.Array) -> jax.Array:
    if self._is_brace:
      return jp.zeros(3)
    return super().sample_command(rng)

  def _sample_scenario(self, rng: jax.Array) -> dict[str, jax.Array]:
    """One projectile scenario. Mass comes from the model (per-lane randomization)."""
    c = self._config.impact
    k_speed, k_dist, k_h, k_az, k_t, k_miss, k_off, k_side, k_ho = jax.random.split(rng, 9)
    ho = self._config.brace.handover_time_range
    handover_step = jp.where(
        self._handover_policy is not None,
        jp.round(jax.random.uniform(k_ho, minval=ho[0], maxval=ho[1]) / self.dt).astype(jp.int32),
        jp.int32(0))
    mass = self.mjx_model.body_mass[self._proj_body]
    speed = jax.random.uniform(k_speed, minval=c.speed_range[0], maxval=c.speed_range[1])
    dist = jax.random.uniform(k_dist, minval=c.range_dist[0], maxval=c.range_dist[1])
    height = jax.random.uniform(k_h, minval=c.height_range[0], maxval=c.height_range[1])
    az = jp.deg2rad(c.azimuth_range_deg)
    azimuth = jax.random.uniform(k_az, minval=-az, maxval=az)   # relative to heading at launch
    t_hit = jax.random.uniform(k_t, minval=c.hit_time_range[0], maxval=c.hit_time_range[1])
    flight = dist / speed
    t_launch = jp.maximum(t_hit - flight, c.min_launch_time)
    is_miss = jax.random.uniform(k_miss) < c.miss_fraction
    off = jax.random.uniform(k_off, minval=c.miss_offset_range[0], maxval=c.miss_offset_range[1])
    side = jp.where(jax.random.uniform(k_side) < 0.5, -1.0, 1.0)
    lateral = jp.where(is_miss, side * off, 0.0)
    dir_xy = jp.array([jp.cos(azimuth), jp.sin(azimuth)])   # rotated by the heading at launch
    perp = jp.array([-dir_xy[1], dir_xy[0]])
    return {
        # scenario
        "proj_azimuth_rel": azimuth,
        "proj_mass": mass,
        "proj_speed": speed,
        "proj_momentum": mass * speed,
        "proj_dir_xy": dir_xy,
        "proj_perp_xy": perp,
        "proj_dist": dist,
        "proj_height": height,
        "proj_lateral": lateral,
        "proj_is_miss": is_miss,
        "proj_launch_step": jp.round(t_launch / self.dt).astype(jp.int32),
        "t_hit_nominal": t_launch + flight,
        # Optional evaluation overrides; default training keeps pelvis-relative aim.
        # These keys exist at reset so applying an override preserves the info pytree.
        "proj_enabled": jp.array(True),
        "proj_fixed_trajectory": jp.array(False),
        "proj_fixed_launch_pos": jp.zeros(3),
        "proj_fixed_launch_vel": jp.zeros(3),
        "proj_launch_pos": jp.zeros(3),
        "proj_launch_vel": jp.zeros(3),
        "proj_launch_fixed": jp.array(False),   # True: use the stored pos/vel (replay)
        "handover_step": handover_step,
        # outcome latches
        "proj_launched": jp.array(False),
        "impact_contact": jp.array(False),
        "contact_step": jp.int32(-1),
        "fell": jp.array(False),
        "fell_before_launch": jp.array(False),
        "terminated": jp.array(False),
        "term_reason": jp.int32(TERM_NONE),
        "term_step": jp.int32(-1),
        "down_steps": jp.int32(0),
        "ep_step": jp.int32(0),
    }

  # ---- reset / step --------------------------------------------------------------
  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, k_scn = jax.random.split(rng)
    state = super().reset(rng)
    state.info.update(self._sample_scenario(k_scn))
    rng, k_cmd = jax.random.split(rng)
    # BRACE training with handover: the walker needs a real walking command.
    cmd_nominal = (JoystickRobotSliced.sample_command(self, k_cmd)
                   if self._handover_policy is not None else state.info["command"])
    state.info.update({
        "command_nominal": cmd_nominal,
        "brace_active": jp.array(False),
        "brace_steps": jp.int32(0),
        # Privileged object state (present at reset so the info pytree is identical
        # across reset/step, as lax.scan requires).
        "obj_pos": self._proj_pos(state.data),
        "obj_vel": self._proj_vel(state.data),
        "obj_rel_pos": self._proj_pos(state.data) - self._pelvis_pos(state.data),
    })
    if self._is_aware:
      state.info.update(self._aware_init())
      state = state.replace(obs=self._get_obs(state.data, state.info, self._feet_contact(state.data)))
    return state

  # ---- object observation for the end-to-end baseline --------------------------------
  def _aware_init(self) -> dict:
    d = self._det_mod.init_state(self._det_cfg)
    return {"det_buf_pos": d.buf_pos, "det_buf_pelvis": d.buf_pelvis, "det_buf_fwd": d.buf_fwd,
            "det_step": d.step, "det_buf_launched": d.buf_launched,
            "det_last_rel": jp.zeros(3), "det_last_step": jp.int32(-100000),
            "obj_obs": jp.zeros(AWARE_OBS)}

  def _aware_update(self, info: dict, data: mjx.Data) -> dict:
    """Run the detector on the true state; keep the latest delivered detection in the
    robot's heading frame, with its age. Same model as the decision layer's detector."""
    D = self._det_mod
    st = D.DetectorState(info["det_buf_pos"], info["det_buf_pelvis"], info["det_buf_fwd"], info["det_step"],
                         info["det_buf_launched"])
    pelvis = self._pelvis_pos(data)
    fwd = data.xmat[self._pelvis_body].reshape(3, 3)[:, 0]
    info["rng"], k = jax.random.split(info["rng"])
    st, det = D.step(self._det_cfg, st, self._proj_pos(data), pelvis, fwd, info["proj_launched"], k)
    yaw = jp.arctan2(fwd[1], fwd[0])
    c, s_ = jp.cos(yaw), jp.sin(yaw)
    rel_w = det.pos - pelvis
    rel = jp.array([c * rel_w[0] + s_ * rel_w[1], -s_ * rel_w[0] + c * rel_w[1], rel_w[2]])
    last_rel = jp.where(det.valid, rel, info["det_last_rel"])
    last_step = jp.where(det.valid, det.capture_step, info["det_last_step"])
    age = (st.step - last_step).astype(jp.float32) * self.dt
    valid = (age < self._config.aware.stale_s)
    info.update({"det_buf_pos": st.buf_pos, "det_buf_pelvis": st.buf_pelvis, "det_buf_fwd": st.buf_fwd,
                 "det_step": st.step, "det_buf_launched": st.buf_launched,
                 "det_last_rel": last_rel, "det_last_step": last_step,
                 "obj_obs": jp.where(valid, jp.concatenate([jp.ones(1), last_rel, age[None]]), jp.zeros(AWARE_OBS))})
    return info

  def _feet_contact(self, data: mjx.Data):
    return jp.array([data.sensordata[self._mj_model.sensor_adr[i]] > 0 for i in self._feet_floor_found_sensor])

  def _get_obs(self, data: mjx.Data, info: dict, contact: jax.Array):
    obs = super()._get_obs(data, info, contact)
    if self._is_aware:
      obs = dict(obs)
      oo = info.get("obj_obs", jp.zeros(AWARE_OBS))   # parent reset calls this before the info exists
      obs["state"] = jp.hstack([obs["state"], oo])
      obs["privileged_state"] = jp.hstack([obs["privileged_state"], oo,
                                           self._proj_pos(data) - self._pelvis_pos(data), self._proj_vel(data)])
    return obs

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    info = dict(state.info)
    data = state.data

    # --- episode start under Playground's autoreset: resample scenario, clear latches.
    if self._config.impact.resample_on_autoreset and "steps" in info:
      new_ep = info["steps"] == 0
      info["rng"], k_scn = jax.random.split(info["rng"])
      fresh = self._sample_scenario(k_scn)
      for k, v in fresh.items():
        info[k] = jp.where(new_ep, v, info[k])
      info["brace_active"] = jp.where(new_ep, False, info["brace_active"])
      info["brace_steps"] = jp.where(new_ep, 0, info["brace_steps"])
      if self._is_aware:
        for k, v in self._aware_init().items():
          info[k] = jp.where(new_ep, v, info[k])

    # --- mode switch: BRACE zeroes the velocity command seen by policy and reward.
    # In the BRACE training env the command is zero except during the walker's handover.
    handover = info["ep_step"] < info["handover_step"]
    zero_cmd = info["brace_active"] | (self._is_brace & ~handover)
    info["command"] = jp.where(zero_cmd, jp.zeros(3), info["command_nominal"])
    info["brace_steps"] = jp.where(info["brace_active"], info["brace_steps"] + 1, 0)

    launch_now = (
        info["proj_enabled"]
        & (info["ep_step"] >= info["proj_launch_step"])
        & (~info["proj_launched"])
    )

    # BRACE v2 handover: the frozen walker acts until handover_step.
    if self._handover_policy is not None:
      info["rng"], k_ho = jax.random.split(info["rng"])
      a_walk, _ = self._handover_policy(state.obs, k_ho)
      action = jp.where(handover, a_walk, action)

    # Resolve launch pos/vel at the launch step: aim at the pelvis, led by the base velocity
    # over the flight time (aim_lead), unless a replayed trajectory is fixed in info.
    pelvis = self._pelvis_pos(data)
    # Launch direction = heading at launch rotated by the sampled relative azimuth. The
    # object comes FROM dir_xy, so azimuth 0 means straight ahead of the robot.
    fwd = data.xmat[self._pelvis_body].reshape(3, 3)[:, 0]
    yaw = jp.arctan2(fwd[1], fwd[0]) + info["proj_azimuth_rel"]
    dir_now = jp.array([jp.cos(yaw), jp.sin(yaw)])
    info["proj_dir_xy"] = jp.where(launch_now, dir_now, info["proj_dir_xy"])
    info["proj_perp_xy"] = jp.where(launch_now, jp.array([-dir_now[1], dir_now[0]]), info["proj_perp_xy"])
    flight_t = info["proj_dist"] / info["proj_speed"]
    base_v = jp.where(self._config.impact.aim_lead, data.qvel[0:3], jp.zeros(3))
    aim = pelvis + base_v * flight_t
    launch_xy = aim[:2] + info["proj_dist"] * info["proj_dir_xy"] + info["proj_lateral"] * info["proj_perp_xy"]
    target_xy = aim[:2] + info["proj_lateral"] * info["proj_perp_xy"]
    d_xy = target_xy - launch_xy
    vel_xy = d_xy / (jp.linalg.norm(d_xy) + 1e-6) * info["proj_speed"]
    target_z = aim[2] + self._config.impact.aim_height
    launch_pos = jp.array([launch_xy[0], launch_xy[1], info["proj_height"]])
    launch_vel = jp.array([vel_xy[0], vel_xy[1], (target_z - info["proj_height"]) / flight_t])
    # A paired evaluation supplies the same external trajectory to each policy,
    # instead of retargeting the projectile after their robot states have diverged.
    launch_pos = jp.where(
        info["proj_fixed_trajectory"], info["proj_fixed_launch_pos"], launch_pos)
    launch_vel = jp.where(
        info["proj_fixed_trajectory"], info["proj_fixed_launch_vel"], launch_vel)
    info["proj_launch_pos"] = jp.where(launch_now, launch_pos, info["proj_launch_pos"])
    info["proj_launch_vel"] = jp.where(launch_now, launch_vel, info["proj_launch_vel"])

    # Place and release the projectile at launch; before that it stays parked.
    qpos = data.qpos
    qvel = data.qvel
    a, b = self._proj_qpos_adr, self._proj_qvel_adr
    qpos = jp.where(launch_now, qpos.at[a : a + 3].set(launch_pos), qpos)
    qvel = jp.where(launch_now, qvel.at[b : b + 3].set(launch_vel), qvel)
    parked = ~(info["proj_launched"] | launch_now)
    qpos = jp.where(parked, qpos.at[a : a + 3].set(self._init_q[a : a + 3]), qpos)
    qvel = jp.where(parked, qvel.at[b : b + 6].set(0.0), qvel)
    if self._config.impact.hold_base:
      # Pin the robot's floating base: reset its pose to the keyframe and zero its velocity.
      qpos = qpos.at[0:7].set(self._init_q[0:7])
      qvel = qvel.at[0:6].set(0.0)
    state = state.replace(data=data.replace(qpos=qpos, qvel=qvel), info=info)
    state = super().step(state, action)
    if self._handover_policy is not None:
      state = state.replace(reward=jp.where(handover, 0.0, state.reward))

    touch = jp.any(jp.array([state.data.sensordata[s] > 0 for s in self._impact_found_adrs]))
    info = state.info
    # Parent may resample the command (step > 500); keep the nominal copy in sync.
    info["command_nominal"] = jp.where(zero_cmd, info["command_nominal"], info["command"])
    info["proj_launched"] = info["proj_launched"] | launch_now
    first_contact = touch & ~info["impact_contact"]
    info["contact_step"] = jp.where(first_contact, info["ep_step"], info["contact_step"])
    info["impact_contact"] = info["impact_contact"] | touch

    # Termination bookkeeping. Parent `done` = inverted torso | self-contact | NaN.
    parent_done = state.done > 0
    down = self.get_gravity(state.data, "torso")[-1] < 0.5
    info["down_steps"] = jp.where(down, info["down_steps"] + 1, 0)
    tilt_now = info["down_steps"] >= 10
    fell_now = parent_done | tilt_now
    new_term = fell_now & ~info["terminated"]
    info["term_reason"] = jp.where(
        new_term, jp.where(parent_done, TERM_PARENT, TERM_TILT), info["term_reason"])
    info["term_step"] = jp.where(new_term, info["ep_step"], info["term_step"])
    info["terminated"] = info["terminated"] | fell_now
    info["fell_before_launch"] = info["fell_before_launch"] | (fell_now & ~info["proj_launched"])
    info["fell"] = info["fell"] | fell_now
    info["ep_step"] = info["ep_step"] + 1

    # Privileged object state for the perception module.
    info["obj_pos"] = self._proj_pos(state.data)
    info["obj_vel"] = self._proj_vel(state.data)
    info["obj_rel_pos"] = info["obj_pos"] - self._pelvis_pos(state.data)
    return state.replace(info=info)

  # ---- BRACE reward terms ----------------------------------------------------------
  def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
    r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
    feet = data.site_xpos[self._feet_site_id]                   # (2, 3)
    sep = jp.linalg.norm(feet[0, :2] - feet[1, :2])
    r["feet_separation"] = jp.square(sep - self._config.brace.feet_sep_target)
    r["feet_contact"] = jp.mean(contact.astype(jp.float32))
    return r
