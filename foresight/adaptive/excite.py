# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""Random excitation arm for world-model data generation (candidate-module protocol of bench.py).

The arm requests a smooth, zero-mean random offset on the leg servos so that recorded
episodes contain corrections that are *not* correlated with the fault: a world model that
must predict the servo's response to a trial correction needs to have seen corrections of
every sign and size, under every gain. The offset is stateless and deterministic: an
exponentially smoothed sum of per-step Gaussian draws keyed by (episode key, step), so the
same scenario reproduces the same excitation. The bench applies the common bound and slew
limits on top, exactly as for every other arm.

Protocol (bench.MethodSpec.candidate): init(n, nu) -> state; update(state, packet, mask,
rls, t) -> state; correction(state, rls, reference, t) -> (requested (n, nu), reason (n, nu)).
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np


def make(leg_mask, seed=0, sigma_rad=0.08, rho=0.85, memory=8, clip_rad=0.15):
    """Build the candidate module. leg_mask: (nu,) bool; sigma_rad: stationary std of the offset."""
    leg = jp.asarray(np.asarray(leg_mask, bool))
    weights = jp.asarray([rho ** k for k in range(memory)], jp.float32) * float(np.sqrt(1.0 - rho * rho))

    class Excite:
        name = "excite"

        @staticmethod
        def init(n, nu):
            keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(jp.arange(n, dtype=jp.int32))
            return {"key": keys, "nu": jp.int32(nu)}

        @staticmethod
        def update(state, packet, mask, rls, t):
            return state

        @staticmethod
        def correction(state, rls, reference, t):
            n, nu = reference.shape

            def one(key):
                draws = jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(key, t - k), (nu,)))(jp.arange(memory))
                x = jp.sum(weights[:, None] * draws, axis=0) * sigma_rad
                return jp.clip(x, -clip_rad, clip_rad) * leg

            requested = jax.vmap(one)(state["key"]).astype(jp.float32)
            return requested, jp.zeros((n, nu), jp.int32)

    return Excite
