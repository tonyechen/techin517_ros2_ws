"""Calibration-offset shim between the ROS read/write path and the joint
frame `lerobot.SO101Follower` uses.

Why this exists
---------------
The grab_and_pour_right_v5 ACT policy was trained on data captured via
`lerobot-record`, which reads the SO-101 follower directly through
`lerobot.SO101Follower` and applies the calibration JSON its own way.
At runtime through Rosetta, the same physical pose is reported by the
ROS stack (`feetech_ros2_driver` + xacro-baked calibration in
`soa_bringup`) with significant per-joint offsets, e.g.:

  joint           lerobot − ROS (degrees, measured 2026-05-11)
  shoulder_pan    +19.47
  shoulder_lift    +0.80
  elbow_flex       +8.94
  wrist_flex       +4.32
  wrist_roll      +36.37    ← caused wrist-tilt-stuck during grab
  gripper         +16.19    ← caused "gripper closed" misread at start

Because ACT is an absolute-position controller, this offset breaks both
directions: the policy sees the wrong current state, and its commanded
target angle gets sent ~delta-degrees away from where it intended.

This module provides a contract-level decoder/encoder pair that adds the
per-joint delta on the observation side and subtracts it on the action
side, so the policy sees and writes lerobot-frame values.

Long-term fix lives in soa_bringup/calibration_loader.py and/or
feetech_ros2_driver; this shim unblocks running the trained policy
without touching the driver.

Wired into the contract via:
  observations:
    - key: observation.state
      ...
      decoder: soa_bringup.policy_calibration:decode_state
      # NOTE: do not also set unit_conversion: rad2deg; the decoder
      # already converts radians -> degrees AND adds the offset.

  actions:
    - key: action
      publish: { topic: /follower/arm_fwd_controller/commands,
                 type: std_msgs/msg/Float64MultiArray, ... }
      selector: { names: [...arm joints...] }
      encoder: soa_bringup.policy_calibration:encode_action
      # NOTE: do not also set unit_conversion: rad2deg.

    - key: action
      publish: { topic: /follower/gripper_fwd_controller/commands,
                 type: std_msgs/msg/Float64MultiArray, ... }
      selector: { names: [position.gripper] }
      encoder: soa_bringup.policy_calibration:encode_action

Updating offsets
----------------
1. Hold the arm in one repeatable pose.
2. Read via ROS:    ros2 topic echo /follower/joint_states --once
3. Stop soa_bringup so /dev/ttyACM3 is free.
4. Read via lerobot:
       from pathlib import Path
       from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
       cfg = SO101FollowerConfig(port='/dev/ttyACM3', id='gix-follower4',
           calibration_dir=Path('/home/ubuntu/techin517/huggingface/lerobot/calibration/robots/so101_follower'))
       r = SO101Follower(cfg); r.connect(calibrate=False); print(r.get_observation()); r.disconnect()
5. Compute lerobot_deg - rad2deg(ros_radians) per joint; write into
   JOINT_OFFSETS_DEG below.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rosidl_runtime_py.utilities import get_message


# Per-joint offset to ADD to rad2deg(ROS reading) to get the lerobot frame
# the policy was trained on. ACTION publishing applies the inverse.
JOINT_OFFSETS_DEG: dict[str, float] = {
    "shoulder_pan":  20.25,
    "shoulder_lift":  -7.80,
    "elbow_flex":     13.94,
    "wrist_flex":     2.16,
    "wrist_roll":    36.37,
    "gripper":       16.19,
}


def _joint_name_from_selector(selector: str) -> str:
    """'position.shoulder_pan' -> 'shoulder_pan'; 'shoulder_pan' -> 'shoulder_pan'."""
    return selector.split(".", 1)[1] if "." in selector else selector


def decode_state(msg: Any, spec) -> np.ndarray:
    """JointState (ROS radians) -> policy-frame degrees, with offset added.

    Replaces both the default JointState decoder AND the unit_conversion:
    rad2deg step — do NOT set unit_conversion on the spec that uses this
    decoder, or the framework will apply rad2deg a second time.
    """
    if not spec.names:
        raise ValueError(
            "so101_calib_offsets.decode_state requires selector.names "
            "(e.g. ['position.shoulder_pan', ...])."
        )

    name_to_idx = {n: i for i, n in enumerate(msg.name)}
    out = np.empty(len(spec.names), dtype=np.float64)

    for i, selector in enumerate(spec.names):
        if "." in selector:
            field, joint_name = selector.split(".", 1)
        else:
            field, joint_name = "position", selector

        if joint_name not in name_to_idx:
            raise ValueError(
                f"Joint '{joint_name}' not in JointState message. "
                f"Available: {list(msg.name)}"
            )

        ros_rad = float(getattr(msg, field)[name_to_idx[joint_name]])
        deg = float(np.rad2deg(ros_rad))
        out[i] = deg + JOINT_OFFSETS_DEG.get(joint_name, 0.0)

    return out


def encode_action(action_vec: np.ndarray, spec, stamp_ns: int | None = None) -> Any:
    """Policy-frame degrees -> Float64MultiArray of ROS-frame radians.

    Replaces both the default Float64MultiArray encoder AND the
    unit_conversion: rad2deg step — do NOT set unit_conversion on the
    spec that uses this encoder.
    """
    _ = stamp_ns  # Float64MultiArray has no header

    if not spec.names:
        raise ValueError(
            "so101_calib_offsets.encode_action requires selector.names."
        )

    arr_deg = np.asarray(action_vec, dtype=np.float64).flatten()
    if arr_deg.size != len(spec.names):
        raise ValueError(
            f"action length ({arr_deg.size}) != selector.names length "
            f"({len(spec.names)})"
        )

    arr_ros_deg = np.empty_like(arr_deg)
    for i, selector in enumerate(spec.names):
        joint_name = _joint_name_from_selector(selector)
        arr_ros_deg[i] = arr_deg[i] - JOINT_OFFSETS_DEG.get(joint_name, 0.0)

    if getattr(spec, "clamp", None) is not None:
        arr_ros_deg = np.clip(arr_ros_deg, spec.clamp[0], spec.clamp[1])

    arr_rad = np.deg2rad(arr_ros_deg)

    msg_cls = get_message(spec.msg_type)
    msg = msg_cls()
    msg.data = arr_rad.tolist()
    return msg
