"""Causal single-environment adapter for the G1 depth-navigation development gate.

Shares the same source-indexed DECLARED sensor model, RLS estimator and frozen
heuristic with the existing paired actuator bench; never reads true gain,
fault onset/return, or the true obstacle pose to make a correction decision.

A packet produced by MuJoCo at the end of step t is queued with source_step=t
and can only be assimilated after its random delivery latency. Correction for
step t uses only packets released before the action for step t is applied.
"""
from __future__ import annotations

import jax
import jax.numpy as jp

from foresight.adaptive import estimation as E
from foresight.adaptive import sensing as S

RELEASE_PER_STEP = 3


def frozen_heuristic_configs(record):
    """Read a registered heuristic record without silently changing defaults."""
    if not isinstance(record, dict):
        raise ValueError("frozen heuristic must be a JSON dictionary")
    # The baseline JSON also carries a provenance-only "tuned_on" block.
    # Accept it but NEVER treat tuning metadata as a live controller input.
    allowed = {"rls", "heuristic", "tuned_on"}
    if not set(record).issubset(allowed):
        raise ValueError("unexpected fields in frozen heuristic")
    if "tuned_on" in record and not isinstance(record["tuned_on"], dict):
        raise ValueError("frozen heuristic tuned_on must be provenance metadata")
    return E.RLSConfig(**record.get("rls", {})), E.HeuristicConfig(**record.get("heuristic", {}))


class SingleCausalAdapter:
    def __init__(self, env, frozen_record, seed, telemetry=S.DECLARED,
                 method="heuristic_gate"):
        if method not in ("heuristic_gate", "estimated_inverse"):
            raise ValueError("unknown causal adapter method")
        self.env = env
        self.method = method
        self.telemetry = telemetry
        self.seed = int(seed)
        self.rls_config, self.heuristic_config = frozen_heuristic_configs(frozen_record)
        nu = int(env.action_size)
        self.rls = E.rls_init(nu, self.rls_config)
        self.queue = S.queue_init(nu, S.queue_slots(self.telemetry, RELEASE_PER_STEP))
        kp = jp.asarray(env.mj_model.actuator_gainprm[:, 0], jp.float32)
        if kp.shape != (nu,):
            raise ValueError("actuator gains inconsistent with model")
        self.kp = kp
        rls_cfg = self.rls_config
        h_cfg = self.heuristic_config
        tele = self.telemetry

        @jax.jit
        def update(rls, queue, exact, now_step, key):
            packet = S.measure(exact, now_step, tele, key)
            queue = S.queue_push(queue, packet)
            queue, due, mask = S.queue_release(
                queue, now_step, tele.latency_max, RELEASE_PER_STEP)
            for j in range(RELEASE_PER_STEP):
                one = jax.tree_util.tree_map(lambda x: x[j], due)
                rls = E.rls_update(rls, one, mask[j], kp, rls_cfg)
            # Return observer-only packet metadata after the same causal update.
            # It is never fed back to the controller as privileged labels.
            return rls, queue, packet, due, mask

        @jax.jit
        def choose(rls, reference, now_step):
            gated, gate_reason = E.heuristic_gate(
                rls, reference, now_step, env.dt, h_cfg)
            if method == "estimated_inverse":
                desired = E.estimated_inverse(rls, reference, now_step, env.dt)
                reason = jp.full(gate_reason.shape, E.REASON_APPLY, jp.int32)
            else:
                desired, reason = gated, gate_reason
            return desired, reason, gate_reason

        self._update = update
        self._choose = choose
        self.last_reason = None
        self.last_gate_reason = None
        self.last_delivery = None

    def requested_offset(self, nominal_policy_action, step):
        """Generate a bounded *request* using no injected physics/scene truth."""
        env = self.env
        nominal = env._default_pose + nominal_policy_action * env._config.action_scale
        reference = jp.where(env._adaptive_ctrl_limited,
                             jp.clip(nominal, env._adaptive_ctrl_range[:, 0],
                                     env._adaptive_ctrl_range[:, 1]),
                             nominal)
        offset, reason, gate_reason = self._choose(
            self.rls, reference, jp.int32(step))
        self.last_reason = reason
        self.last_gate_reason = gate_reason
        return offset

    def assimilate_captured(self, resulting_info, step):
        """Observe the current step only AFTER physics completes."""
        exact = {k: v for k, v in resulting_info.items() if k.startswith("telemetry_")}
        expected = {
            "telemetry_joint_position_rad",
            "telemetry_joint_velocity_rad_s",
            "telemetry_held_target_rad",
            "telemetry_applied_joint_torque_nm",
            "telemetry_regression_valid",
        }
        if not expected.issubset(exact):
            raise ValueError("missing source-aligned telemetry fields")
        rng = jax.random.fold_in(jax.random.PRNGKey(self.seed), jp.uint32(step))
        self.rls, self.queue, packet, due, mask = self._update(
            self.rls, self.queue, exact, jp.int32(step), rng)
        self.last_delivery = {
            "capture_source_step": packet.source_step,
            "capture_arrival_step": packet.arrival_step,
            "source_steps": due.source_step,
            "arrival_steps": due.arrival_step,
            "release_mask": mask,
            "release_step": int(step),
            # Capture t occurs after action t. Even a zero-delay packet
            # processed here first becomes available to decision t+1.
            "decision_usable_from_tick": int(step) + 1,
            "released_valid_joints": due.valid,
        }

    def evidence(self):
        """Report estimator status without exposing injected gain labels."""
        return {
            "valid_sample_joints": int(jp.sum(self.rls.n_valid > 0)),
            "valid_samples_total": int(jp.sum(self.rls.n_valid)),
            "gain_estimate_leg_mean": float(jp.mean(self.rls.g_hat[jp.asarray(
                self.env.leg_actuator_mask, dtype=bool)])),
            "lost_packets": int(self.queue.lost),
            "released_packets": int(self.queue.released),
        }
