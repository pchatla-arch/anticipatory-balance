# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""Command updates for the inspected rss2025 G1 observation contract.

The actor's state begins with local velocity (3), gyro (3), gravity (3),
and command (3). The privileged observation begins with that same state.
With config.history_len = K > 1 the actor's "state" is K such frames,
flattened (K x 103); the command sits at [9:12] of every frame. The
privileged observation is never history-stacked. Updating only the command
slice of each frame preserves the sampled sensor noise and its RNG state.
This helper accepts NumPy or JAX arrays; the caller supplies concatenate.
"""
from collections.abc import Mapping


def _replace_command_frames(value, command, frames, concatenate):
  """Replace positions [9:12] of each of `frames` equal blocks of value's last axis."""
  if frames < 1 or value.shape[-1] % frames != 0:
    raise ValueError(f"observation width {value.shape[-1]} is not {frames} equal frames")
  flen = value.shape[-1] // frames
  if flen < 12:
    raise ValueError("G1 frame is too short for its command field")
  cmd = command.astype(value.dtype)
  parts = []
  for i in range(frames):
    base = i * flen
    parts.extend([value[..., base:base + 9], cmd, value[..., base + 12:base + flen]])
  return concatenate(parts, axis=-1)


def replace_command_observation(obs: Mapping, command, *, concatenate, state_frames=1):
  """Return observations with the effective command, without mutating inputs.

  Supported contract: rss2025 G1 state/privileged_state observations. The actor
  "state" carries `state_frames` history frames (1 for the nominal walker, K for
  a history-conditioned walker); `privileged_state`, when present, is one frame.
  command must have the actor single-frame leading dimensions plus a trailing 3.
  An upstream observation-layout change requires revisiting this adapter.
  """
  if "state" not in obs:
    raise ValueError("G1 command adapter requires a 'state' observation")
  state = obs["state"]
  if state.ndim < 1 or state.shape[-1] < 12 * state_frames:
    raise ValueError("G1 state is too short for its command field")
  expected = state.shape[:-1] + (3,)
  if command.shape != expected:
    raise ValueError(f"command shape {command.shape} does not match {expected}")
  result = dict(obs)
  result["state"] = _replace_command_frames(state, command, state_frames, concatenate)
  if "privileged_state" in obs:
    priv = obs["privileged_state"]
    if priv.shape[:-1] != state.shape[:-1] or priv.shape[-1] < 12:
      raise ValueError("privileged_state does not share the actor's leading shape")
    result["privileged_state"] = _replace_command_frames(priv, command, 1, concatenate)
  return result
