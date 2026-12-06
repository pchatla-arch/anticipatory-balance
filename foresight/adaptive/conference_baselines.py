"""Independent exploratory comparators for the causal bench API.

Not reproductions of ACTUS or PACE. Tune GLR threshold/noise on validation only.
No injected gain, onset, current simulator state, or future packet is consumed.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class Config(NamedTuple):
    window: int = 12
    sigma_y: float = 0.01  # rad; normalized regression residual noise
    threshold: float = 6.0  # log likelihood ratio; exploratory, calibrate
    min_samples: int = 5
    max_age_steps: int = 5


class State(NamedTuple):
    xx: jax.Array
    xr: jax.Array
    source: jax.Array


def make(mode, kp, leg_mask, cfg=Config(), dt=0.02):
    """Object satisfies bench init/update/correction, batched (n, nu)."""
    if mode not in ('glr_regression', 'alias_minimax'):
        raise ValueError(mode)
    if not (cfg.window >= cfg.min_samples >= 1 and cfg.sigma_y > 0 and
            cfg.threshold >= 0 and cfg.max_age_steps >= 0 and dt > 0):
        raise ValueError('invalid comparator config')
    kp = jnp.asarray(kp, jnp.float32)
    leg = jnp.asarray(leg_mask, bool)

    class Comparator:
        def init(self, n, nu):
            return State(jnp.zeros((n, cfg.window, nu), jnp.float32),
                         jnp.zeros((n, cfg.window, nu), jnp.float32),
                         jnp.full((n, cfg.window), -1, jnp.int32))

        def update(self, state, packet, released, rls, t):
            del rls, t
            if mode == 'alias_minimax':
                return state
            rows = jnp.arange(state.xx.shape[0])
            slot = jnp.mod(packet.source_step, cfg.window)
            phi = packet.target_rad - packet.position_rad
            safe_kp = jnp.where(jnp.abs(kp) > 1e-6, kp, 1.)
            y = packet.torque_nm / safe_kp
            use = (packet.valid & leg & (jnp.abs(kp) > 1e-6) &
                   jnp.isfinite(phi) & jnp.isfinite(y) & (jnp.abs(phi) >= 1e-3))
            xx = jnp.where(use, phi * phi, 0.)
            xr = jnp.where(use, phi * (y - phi), 0.)
            xx = jnp.where(released[:, None], xx, state.xx[rows, slot])
            xr = jnp.where(released[:, None], xr, state.xr[rows, slot])
            source = jnp.where(released, packet.source_step, state.source[rows, slot])
            return State(state.xx.at[rows, slot].set(xx),
                         state.xr.at[rows, slot].set(xr),
                         state.source.at[rows, slot].set(source))

        def correction(self, state, rls, reference, t):
            age = t - rls.last_source_step
            fresh = (rls.last_source_step >= 0) & (age >= 0) & (age <= cfg.max_age_steps)
            qhat = rls.last_position + rls.last_velocity * jnp.maximum(age, 0) * dt
            ready = (rls.n_valid >= cfg.min_samples) & fresh & leg
            g = jnp.clip(rls.g_hat, .2, 1.5)
            gap = reference - qhat
            if mode == 'alias_minimax':
                # Exact two-hypothesis minimax at fixed regressor: physical g vs healthy motor + sensor scale g.
                desired = (1. - g) / (1. + g) * gap
                apply = ready & (g < 1.)
            else:
                # Maximized Gaussian log-likelihood ratio for H0:g=1 vs free constant g in last W source ticks.
                source_age = t - state.source
                valid = ((state.source >= 0) & (source_age >= 0) &
                         (source_age <= cfg.window))[..., None]
                xx = jnp.where(valid, state.xx, 0.)
                xr = jnp.where(valid, state.xr, 0.)
                denom = jnp.sum(xx, axis=1)
                score = jnp.sum(xr, axis=1)**2 / (2 * cfg.sigma_y**2 * jnp.maximum(denom, 1e-12))
                count = jnp.sum(xx > 0, axis=1)
                apply = ready & (count >= cfg.min_samples) & (score >= cfg.threshold)
                desired = (1./g - 1.) * gap
            apply = apply & jnp.isfinite(desired)
            return jnp.where(apply, desired, 0.).astype(jnp.float32), jnp.where(apply, 0, 3).astype(jnp.int32)

    return Comparator()


def self_test():
    class Packet(NamedTuple):
        source_step: jax.Array
        target_rad: jax.Array
        position_rad: jax.Array
        torque_nm: jax.Array
        valid: jax.Array

    class RLS(NamedTuple):
        last_source_step: jax.Array
        last_position: jax.Array
        last_velocity: jax.Array
        n_valid: jax.Array
        g_hat: jax.Array

    a = jnp.array([[.7], [1.]], jnp.float32)
    x = jnp.full((2, 1), .1)
    zero = jnp.zeros_like(x)
    rls = RLS(jnp.full((2, 1), 5), zero, zero, jnp.full((2, 1), 6), a)
    cfg = Config()
    glr = make('glr_regression', [100.], [True], cfg)
    state = glr.init(2, 1)
    update = jax.jit(glr.update)
    for t in range(6):
        p = Packet(jnp.full((2,), t), x, zero, 100*a*x, jnp.ones((2,1), bool))
        state = update(state, p, jnp.ones((2,), bool), rls, t)
    offset, _ = jax.jit(glr.correction)(state, rls, x, 6)
    assert jnp.allclose(offset[:, 0], jnp.array([.1*(1/.7-1), 0.]), atol=1e-6)
    stale, _ = jax.jit(glr.correction)(state, rls, x, 20)
    assert jnp.allclose(stale, 0.)
    missed = update(state, p, jnp.zeros((2,), bool), rls, 6)
    assert jnp.array_equal(missed.xx, state.xx) and jnp.array_equal(missed.source, state.source)
    minimax = make('alias_minimax', [100.], [True], cfg)
    m, _ = jax.jit(minimax.correction)(minimax.init(2,1), rls, x, 6)
    assert jnp.allclose(m[:, 0], jnp.array([.1*(1-.7)/(1+.7), 0.]), atol=1e-6)
    print('PASS: JAX jit batched GLR alarm, healthy no-alarm, dropout/staleness, analytic minimax; synthetic only.')


if __name__ == '__main__':
    self_test()
