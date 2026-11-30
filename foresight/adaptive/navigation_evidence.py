"""Small evaluator-only helpers for durable navigation evidence.

This module has no simulator or controller imports. It does not choose actions.
JSON records retain invalid numeric fields as null, with separate finite flags;
they never write nonstandard NaN tokens or silently count an unexecuted step.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path


SCHEMA_VERSION = 2
TERM_REASON_MAPPING = {
    "0": "none",
    "1": "parent_termination_inversion_self_contact_or_nonfinite",
    "2": "sustained_torso_tilt",
}


def json_value(value):
    """Convert array scalars/containers, keeping nonfinite values explicit as null."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def finite_fields(fields):
    """Name fields with any invalid numeric entry, without NumPy/JAX dependencies."""
    def is_finite(v):
        if hasattr(v, "tolist"):
            v = v.tolist()
        if isinstance(v, dict):
            return all(is_finite(x) for x in v.values())
        if isinstance(v, (list, tuple)):
            return all(is_finite(x) for x in v)
        if v is None:
            return False
        return not isinstance(v, (int, float)) or math.isfinite(v)
    return [k for k, v in fields.items() if not is_finite(v)]


def append_record(stream, record):
    """Commit one JSONL row before the next simulator action starts."""
    stream.write(json.dumps(json_value(record), sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def write_json(path, record):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("w") as stream:
        json.dump(json_value(record), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def checkpoint_digest(root):
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError("checkpoint directory has no files")
    tree = hashlib.sha256()
    for path in files:
        tree.update(path.relative_to(root).as_posix().encode() + b"\0" +
                    hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return tree.hexdigest()


def source_ages(last_source_steps, now):
    return [int(now) - int(t) if int(t) >= 0 else -1 for t in last_source_steps]


def post_step_outcome(*, finite, cylinder_contact, fell, parent_done,
                      terminated, navigator_reason, goal_distance_m,
                      goal_radius_m=0.2):
    """Classify an executed step, prioritizing failures over pre-step goal intent."""
    if not finite:
        return "stop_nonfinite_state"
    if cylinder_contact:
        return "stop_actual_cylinder_contact"
    if fell:
        return "fell"
    if parent_done or terminated:
        return "terminated_without_fall_flag"
    if navigator_reason == "goal_reached" and goal_distance_m <= goal_radius_m:
        return "goal_reached"
    return None
