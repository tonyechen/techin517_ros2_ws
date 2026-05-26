#!/usr/bin/env python3
"""
MoveToJointStates action server for the SOA 5-DOF arm.

Uses pymoveit2 to plan and execute joint-space motion to a target configuration.
Joint names may be specified in the goal; if omitted, all 5 arm joints are assumed
in order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll.

Usage:
    ros2 run soa_functions move_to_joint_states_server
"""

import time
from threading import Thread

import rclpy
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from pymoveit2 import MoveIt2, MoveIt2State

from soa_interfaces.action import MoveToJointStates
from soa_functions import soa_robot


# Joint limits from soa_description/urdf/soa_macro.xacro
_JOINT_LIMITS = {
    'shoulder_pan':  (-2.04786, 2.04786),
    'shoulder_lift': (-1.89089, 1.89089),
    'elbow_flex':    (-1.89021, 1.89021),
    'wrist_flex':    (-1.88913, 1.88913),
    'wrist_roll':    (-2.99306, 2.99306),
}


class MoveToJointStatesServer(Node):

    def __init__(self):
        super().__init__('move_to_joint_states_server')

        # Declare configurable parameters
        self.declare_parameter('max_velocity', 0.5)
        self.declare_parameter('max_acceleration', 0.5)
        self.declare_parameter('num_planning_attempts', 5)
        self.declare_parameter('allowed_planning_time', 3.0)

        # Callback group for pymoveit2 (must be reentrant)
        self._cb_group = ReentrantCallbackGroup()

        # Cache motion/planning settings; applied to each per-arm MoveIt2
        # interface as it is lazily built.
        self._max_velocity = (
            self.get_parameter('max_velocity').get_parameter_value().double_value
        )
        self._max_acceleration = (
            self.get_parameter('max_acceleration').get_parameter_value().double_value
        )
        self._num_planning_attempts = (
            self.get_parameter('num_planning_attempts')
            .get_parameter_value().integer_value
        )
        self._default_planning_time = (
            self.get_parameter('allowed_planning_time')
            .get_parameter_value().double_value
        )

        # One MoveIt2 interface per arm, built on first use so we never
        # construct a planning group the running move_group lacks.
        # Keys: '' (single-arm), 'left', 'right'.
        self._moveit2_by_arm = {}

        # Create action server
        self._action_server = ActionServer(
            self,
            MoveToJointStates,
            'move_to_joint_states',
            self._execute_callback,
            callback_group=self._cb_group,
        )

        self.get_logger().info('MoveToJointStates action server ready')

    def _get_moveit2(self, arm: str):
        """Return the MoveIt2 interface for the requested arm, building it once.

        arm: '' -> single-arm config (group 'arm', unprefixed joints);
             'left'/'right' -> bimanual group 'left_arm'/'right_arm'.
        Returns None if arm is not recognized.
        """
        if arm not in ('', 'left', 'right'):
            return None
        if arm not in self._moveit2_by_arm:
            prefix = f'{arm}_' if arm else ''
            group = f'{arm}_arm' if arm else soa_robot.MOVE_GROUP_ARM
            m = MoveIt2(
                node=self,
                joint_names=soa_robot.joint_names(prefix),
                base_link_name=soa_robot.base_link_name(),
                end_effector_name=soa_robot.end_effector_name(prefix),
                group_name=group,
                callback_group=self._cb_group,
            )
            m.max_velocity = self._max_velocity
            m.max_acceleration = self._max_acceleration
            m.num_planning_attempts = self._num_planning_attempts
            m.allowed_planning_time = self._default_planning_time
            self._moveit2_by_arm[arm] = m
            # Give the joint_state subscription a moment to populate so the
            # first plan has a valid start state.
            for _ in range(30):
                if m.joint_state is not None:
                    break
                time.sleep(0.1)
            self.get_logger().info(
                f"Built MoveIt2 interface for arm='{arm or 'single'}' (group '{group}')"
            )
        return self._moveit2_by_arm[arm]

    def _wait_and_publish_feedback(self, moveit2, goal_handle, joint_names, target_positions):
        """Wait for MoveIt2 execution, publishing feedback each iteration."""
        while moveit2.query_state() != MoveIt2State.IDLE:
            self._publish_feedback(moveit2, goal_handle, joint_names, target_positions)
            time.sleep(0.1)
        # Publish one final feedback with the settled joint error
        self._publish_feedback(moveit2, goal_handle, joint_names, target_positions)
        return moveit2.motion_suceeded

    def _execute_callback(self, goal_handle):
        self.get_logger().info('Received MoveToJointStates goal')

        result = MoveToJointStates.Result()

        # --- Resolve which arm to drive ---
        arm = goal_handle.request.arm
        moveit2 = self._get_moveit2(arm)
        if moveit2 is None:
            goal_handle.abort()
            result.success = False
            result.message = f"Unknown arm '{arm}'. Use 'left', 'right', or '' (single-arm)."
            self.get_logger().warn(result.message)
            return result

        joint_positions = list(goal_handle.request.joint_positions)
        joint_names = list(goal_handle.request.joint_names)

        # Resolve default joint names (prefixed to match the selected arm)
        if not joint_names:
            prefix = f'{arm}_' if arm else ''
            joint_names = soa_robot.joint_names(prefix)

        # --- Validation: length ---
        if len(joint_positions) != len(joint_names):
            goal_handle.abort()
            result.success = False
            result.message = (
                f'Mismatched joint_positions ({len(joint_positions)}) and '
                f'joint_names ({len(joint_names)}) lengths'
            )
            self.get_logger().warn(result.message)
            return result

        # --- Validation: joint limits (limits are keyed by unprefixed name) ---
        for name, pos in zip(joint_names, joint_positions):
            base_name = name[len(arm) + 1:] if arm and name.startswith(f'{arm}_') else name
            if base_name not in _JOINT_LIMITS:
                goal_handle.abort()
                result.success = False
                result.message = f'Unknown joint name: {name}'
                self.get_logger().warn(result.message)
                return result
            lo, hi = _JOINT_LIMITS[base_name]
            if not (lo <= pos <= hi):
                goal_handle.abort()
                result.success = False
                result.message = (
                    f'Joint {name} position {pos:.4f} out of bounds [{lo:.4f}, {hi:.4f}]'
                )
                self.get_logger().warn(result.message)
                return result

        self.get_logger().info(
            f"Target joints (arm='{arm or 'single'}'): {joint_names}, positions: {joint_positions}"
        )

        # --- Plan in joint space ---
        planning_time = self._default_planning_time
        moveit2.allowed_planning_time = planning_time
        moveit2.clear_goal_constraints()

        future = moveit2.plan_async(
            joint_positions=joint_positions,
            joint_names=joint_names,
            start_joint_state=moveit2.joint_state,
        )

        if future is None:
            goal_handle.abort()
            result.success = False
            result.message = 'plan_async() returned None'
            self.get_logger().error(result.message)
            return result

        while not future.done():
            time.sleep(0.1)

        trajectory = moveit2.get_trajectory(future)
        if trajectory is None:
            goal_handle.abort()
            result.success = False
            result.message = 'Planning failed: no trajectory found'
            self.get_logger().error(result.message)
            return result

        # --- Execute ---
        moveit2.execute(trajectory)
        success = self._wait_and_publish_feedback(moveit2, goal_handle, joint_names, joint_positions)

        self._publish_feedback(moveit2, goal_handle, joint_names, joint_positions)

        if success:
            goal_handle.succeed()
            result.success = True
            result.message = 'Reached target joint configuration'
            self.get_logger().info(result.message)
        else:
            goal_handle.abort()
            result.success = False
            result.message = 'Execution failed'
            self.get_logger().error(result.message)

        return result

    def _publish_feedback(self, moveit2, goal_handle, joint_names, target_positions):
        """Publish max absolute joint error between current and target positions."""
        feedback = MoveToJointStates.Feedback()
        try:
            js = moveit2.joint_state
            if js is not None and js.name:
                name_to_pos = dict(zip(js.name, js.position))
                errors = [
                    abs(name_to_pos[n] - t)
                    for n, t in zip(joint_names, target_positions)
                    if n in name_to_pos
                ]
                feedback.max_joint_error = max(errors) if errors else -1.0
            else:
                feedback.max_joint_error = -1.0
        except Exception:
            feedback.max_joint_error = -1.0
        goal_handle.publish_feedback(feedback)


def main(args=None):
    rclpy.init(args=args)

    node = MoveToJointStatesServer()

    # Use MultiThreadedExecutor for pymoveit2 concurrent callbacks
    executor = MultiThreadedExecutor(2)
    executor.add_node(node)

    # Wait for MoveIt2 initialization
    time.sleep(1.0)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
