"""Canonical episode robot-state input contract.

The state-aware SubtaskRBM deliberately supports one versioned proprioceptive
schema. Keeping the HDF5 field, dimensionality, and token spelling in one
module prevents training and rollout scripts from silently drifting apart.
"""

from __future__ import annotations

ROBOT_STATE_SCHEMA = "joint_target_v1"
ROBOT_STATE_HDF5_KEY = "joint_action/vector"
ROBOT_STATE_DIM = 14
ROBOT_STATE_TOKEN = "<|robot_state|>"
MAX_ROBOT_STATE_FRAMES = 8


def validate_robot_state_schema(schema: str | None) -> None:
    if schema != ROBOT_STATE_SCHEMA:
        raise ValueError(
            f"Expected robot_state_schema={ROBOT_STATE_SCHEMA!r}, got {schema!r}"
        )
