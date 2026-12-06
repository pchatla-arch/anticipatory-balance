# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""Per-servo recurrent state-space world model (WM-1) and its two execution-layer methods.

Design freeze v2 (docs/adaptive_execution/DESIGN_FREEZE_V2_20261204.md): one RSSM shared
across the leg servos, deterministic state h (GRU, 64), Gaussian latent z (16), decoder for
the released packet (phi = target - position, y = torque / Kp, velocity), gain head
(g_hat, sigma_hat). Trained in PyTorch by scripts/world_model.py; this module holds the
feature definition shared by training and deployment, a JAX forward pass over exported
weights, and the candidate modules for bench.py:

  wm_inverse   belief-weighted inverse  delta = w (1/g_hat - 1)(r - q_hat),
               w = exp(-sigma_hat^2 / sigma0^2), sigma0 = median sigma_hat on healthy
               validation data (stored with the weights, never tuned on test)
  wm_rollout   imagined-rollout selection of w in {0, .25, .5, .75, 1}: each candidate
               correction is rolled H ticks through the model's prior, scored by the
               predicted tracking error plus lambda |delta|^2, and the best is requested

Both go through the bench's common bound and slew limits like every other method.

Timing. The bench calls update() RELEASE_PER_STEP times per control tick (one per release
slot) and then correction() once. The RSSM steps once per tick, on the last update call:
the packets released during the tick are folded into one observation (the newest valid
packet wins), the action input is the held target the packets report (zero-order held when
none arrives), and correction() is a pure function of the stepped state. Training in
scripts/world_model.py builds the identical per-tick stream from recorded traces.
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np

from foresight.adaptive import estimation as E

FEATURES = 6                          # phi, y, released, valid, gap, velocity  (LE-1 order)
U_DIM = 2                             # held target, change of held target
PHI_SCALE, VEL_SCALE, GAP_SCALE = 0.1, 5.0, 10.0
U_SCALE, DU_SCALE = 1.0, 0.1
HIDDEN, LATENT = 64, 16
G_MIN, G_MAX = 0.2, 1.5
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
DT = 0.02
RELEASE_PER_STEP = 3                  # must equal bench.RELEASE_PER_STEP (asserted by the scripts)


def packet_features(phi, y, valid, gap, vel, released):
    """Observation vector of one tick; zeros when no packet was released (released = 0)."""
    r = released
    return jp.stack([phi / PHI_SCALE * r, y / PHI_SCALE * r, r, valid * r, gap / GAP_SCALE, vel / VEL_SCALE * r], -1)


def action_features(u, u_prev):
    return jp.stack([u / U_SCALE, (u - u_prev) / DU_SCALE], -1)


# ------------------------------------------------------------------------------ JAX forward

def load_params(path):
    z = np.load(path)
    return {k: jp.asarray(z[k]) for k in z.files}


def _linear(p, name, x):
    return x @ p[f"{name}.weight"].T + p[f"{name}.bias"]


def gru_cell(p, x, h):
    """torch.nn.GRUCell semantics with weight_ih (3H, I) in [r, z, n] order."""
    gi = x @ p["gru.weight_ih"].T + p["gru.bias_ih"]
    gh = h @ p["gru.weight_hh"].T + p["gru.bias_hh"]
    i_r, i_z, i_n = jp.split(gi, 3, -1)
    h_r, h_z, h_n = jp.split(gh, 3, -1)
    r = jax.nn.sigmoid(i_r + h_r)
    zg = jax.nn.sigmoid(i_z + h_z)
    n = jp.tanh(i_n + r * h_n)
    return (1.0 - zg) * n + zg * h


def _gauss(p, name, inp):
    hdn = jax.nn.relu(_linear(p, f"{name}.0", inp))
    o = _linear(p, f"{name}.2", hdn)
    mu, raw = jp.split(o, 2, -1)
    return mu, jax.nn.softplus(raw) + 1e-3


def prior(p, h):
    return _gauss(p, "prior", h)


def posterior(p, h, x):
    return _gauss(p, "post", jp.concatenate([h, x], -1))


def decode(p, h, z):
    """Predicted (phi, y, vel) of the NEXT tick's packet in feature scale, and their log-variances."""
    hdn = jax.nn.relu(_linear(p, "dec.0", jp.concatenate([h, z], -1)))
    o = _linear(p, "dec.2", hdn)
    return o[..., :3], jp.clip(o[..., 3:], -8.0, 2.0)


def gain_head(p, h, z):
    hdn = jax.nn.relu(_linear(p, "gain.0", jp.concatenate([h, z], -1)))
    o = _linear(p, "gain.2", hdn)
    g = G_MIN + (G_MAX - G_MIN) * jax.nn.sigmoid(o[..., 0])
    logvar = jp.clip(o[..., 1], -8.0, 2.0)
    return g, logvar


def rssm_step(p, h, z_prev, a_prev, x, has_obs):
    """One tick: h <- GRU([z_prev, a_prev, x], h); z = posterior mean if a packet was observed else prior mean.

    The released packet enters the deterministic path directly (a filtering state-space model, so the
    gain evidence of hundreds of packets is integrated without passing through the 16-d latent); the
    latent carries the residual stochasticity the decoder needs. Imagination feeds x = no packet.
    """
    h = gru_cell(p, jp.concatenate([z_prev, a_prev, x], -1), h)
    mu_p, _ = prior(p, h)
    mu_q, _ = posterior(p, h, x)
    z = jp.where(has_obs[..., None], mu_q, mu_p)
    return h, z


def no_packet_features(gap_ticks):
    """Observation vector of a tick without a released packet: zeros except the gap feature."""
    gap = jp.minimum(gap_ticks.astype(jp.float32), GAP_SCALE) / GAP_SCALE
    return jp.stack([jp.zeros_like(gap)] * 4 + [gap, jp.zeros_like(gap)], -1)


def rollout_scan(p, h, z, u0, u_prev0, u_target, gap0, steps):
    """Prior imagination with the target u_target held for `steps` ticks and no packets arriving
    (gap grows from gap0); returns predicted phi (steps, ...)."""
    def body(carry, k):
        h, z, u_p, u_pp = carry
        a = action_features(u_p, u_pp)
        x = no_packet_features(gap0 + 1 + k)
        h, z = rssm_step(p, h, z, a, x, jp.zeros(z.shape[:-1], bool))
        mean, _ = decode(p, h, z)
        return (h, z, u_target, u_p), mean[..., 0] * PHI_SCALE

    _, phi = jax.lax.scan(body, (h, z, u0, u_prev0), jp.arange(steps))
    return phi


# ------------------------------------------------------------------------------ candidate modules

def make(params, leg_mask, kp, mode="wm_inverse", sigma0=None, horizon=5, lam=0.01, bound_rad=0.2,
         release_per_step=RELEASE_PER_STEP):
    """Candidate module for bench.MethodSpec(candidate=...). params: dict of jp arrays (load_params)."""
    leg = jp.asarray(np.asarray(leg_mask, bool))
    kp = jp.asarray(kp, jp.float32)
    sigma0 = float(params["sigma0"]) if sigma0 is None else float(sigma0)
    assert mode in ("wm_inverse", "wm_rollout", "wm_cautious")
    grid = jp.asarray(W_GRID, jp.float32)
    R = int(release_per_step)

    def init_one(nu):
        return {
            "h": jp.zeros((nu, HIDDEN), jp.float32), "z": jp.zeros((nu, LATENT), jp.float32),
            # u: held target of the last stepped tick (zero-order held from the newest packet),
            # u_prev: the tick before; u_acc: newest packet target seen during the current tick
            "u": jp.zeros((nu,), jp.float32), "u_prev": jp.zeros((nu,), jp.float32), "u_acc": jp.zeros((nu,), jp.float32),
            "x": jp.zeros((nu, FEATURES), jp.float32), "has_obs": jp.zeros((nu,), bool),
            "last_release": jp.full((nu,), -1, jp.int32), "calls": jp.int32(0),
            "g_hat": jp.ones((nu,), jp.float32), "sigma": jp.full((nu,), sigma0, jp.float32),
        }

    def update_one(s, pkt, released, t):
        # 1. fold the packet (if released and valid) into this tick's observation
        phi = pkt.target_rad - pkt.position_rad
        y = pkt.torque_nm / kp
        x = packet_features(phi, y, pkt.valid.astype(jp.float32), jp.zeros_like(phi), pkt.velocity_rad_s, jp.ones_like(phi))
        take = released & pkt.valid
        x_acc = jp.where(take[:, None], x, s["x"])
        has = s["has_obs"] | take
        last = jp.where(take, t, s["last_release"])
        u_acc = jp.where(take, pkt.target_rad, s["u_acc"])
        # 2. on the last release slot of the tick, step the model once
        last_slot = (s["calls"] + 1) % R == 0
        gap_now = jp.where(last < 0, 1.0, jp.minimum((t - last).astype(jp.float32), GAP_SCALE) / GAP_SCALE)
        x_tick = x_acc.at[:, 4].set(gap_now)
        a_prev = action_features(s["u"], s["u_prev"])
        h_new, z_new = rssm_step(params, s["h"], s["z"], a_prev, x_tick, has)
        g_new, lv_new = gain_head(params, h_new, z_new)
        step = lambda new, old: jp.where(last_slot, new, old)
        return dict(
            h=step(h_new, s["h"]), z=step(z_new, s["z"]),
            u=step(u_acc, s["u"]), u_prev=step(s["u"], s["u_prev"]), u_acc=u_acc,
            x=step(jp.zeros_like(x_acc), x_acc), has_obs=step(jp.zeros_like(has), has),
            last_release=last, calls=s["calls"] + 1,
            g_hat=step(g_new, s["g_hat"]), sigma=step(jp.exp(0.5 * lv_new), s["sigma"]),
        )

    def correction_one(s, rls, reference, t):
        q_hat, _ = E.causal_position(rls, t, DT)
        base = (1.0 / s["g_hat"] - 1.0) * (reference - q_hat)
        if mode == "wm_cautious":
            # Cautious (Bayes) certainty equivalence: minimize E[(g*m - 1)^2] under g ~ N(mu, sigma^2)
            # over the effective-gain multiplier m, giving m* = mu / (mu^2 + sigma^2). No tuned
            # constant, no threshold; reduces to the plain inverse 1/mu as sigma -> 0.
            mu, var = s["g_hat"], s["sigma"] ** 2
            m_star = mu / (mu ** 2 + var)
            delta = ((m_star - 1.0) * (reference - q_hat)) * leg
            reason = jp.full(delta.shape, E.REASON_APPLY, jp.int32)
            return delta.astype(jp.float32), reason
        if mode == "wm_inverse":
            w = jp.exp(-(s["sigma"] / sigma0) ** 2)
        else:
            gap0 = jp.where(s["last_release"] < 0, GAP_SCALE, (t - s["last_release"]).astype(jp.float32))

            def cost(wk):
                delta = jp.clip(wk * base, -bound_rad, bound_rad)
                phi = rollout_scan(params, s["h"], s["z"], s["u"], s["u_prev"], reference + delta, gap0, horizon)
                q_pred = (reference + delta)[None] - phi
                return ((reference[None] - q_pred) ** 2).sum(0) + lam * delta ** 2
            costs = jax.vmap(cost)(grid)                     # (W, nu)
            w = grid[jp.argmin(costs, axis=0)]
        delta = (w * base) * leg
        reason = jp.where(w > 0.0, E.REASON_APPLY, E.REASON_RESIDUAL).astype(jp.int32)
        return delta.astype(jp.float32), reason

    class WorldModelMethod:
        name = mode

        @staticmethod
        def init(n, nu):
            return jax.vmap(lambda _: init_one(nu))(jp.arange(n))

        @staticmethod
        def update(state, packet, mask, rls, t):
            return jax.vmap(lambda s, p, m: update_one(s, p, m, t))(state, packet, mask)

        @staticmethod
        def correction(state, rls, reference, t):
            return jax.vmap(lambda s, r, ref: correction_one(s, r, ref, t))(state, rls, reference)

    return WorldModelMethod


__all__ = ["make", "load_params", "packet_features", "action_features", "rssm_step", "rollout_scan", "gru_cell",
           "prior", "posterior", "decode", "gain_head", "no_packet_features", "FEATURES", "U_DIM", "HIDDEN", "LATENT",
           "PHI_SCALE", "VEL_SCALE", "GAP_SCALE", "U_SCALE", "DU_SCALE", "G_MIN", "G_MAX", "W_GRID",
           "RELEASE_PER_STEP"]
