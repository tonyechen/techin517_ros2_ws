#!/usr/bin/env python3
"""
Gripper action server for the SOA arm.

Uses pymoveit2 MoveIt2 to control the gripper joint position via the gripper
JointTrajectoryController (FollowJointTrajectory action interface).

Usage:
    ros2 run soa_functions gripper_server
"""

import time

import rclpy
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from pymoveit2 import MoveIt2, MoveIt2State

from soa_interfaces.action import Gripper
from soa_functions import soa_robot


class GripperServer(Node):

    def __init__(self):
        super().__init__('gripper_server')

        # Callback group for pymoveit2 (must be reentrant)
        self._cb_group = ReentrantCallbackGroup()

        # One MoveIt2 gripper interface per arm, built on first use so we never
        # construct a planning group the running move_group lacks.
        # Keys: '' (single-arm), 'left', 'right'.
        self._moveit2_by_arm = {}

        # Create action server
        self._action_server = ActionServer(
            self,
            Gripper,
            'gripper_command',
            self._execute_callback,
            callback_group=self._cb_group,
        )

        self.get_logger().info('Gripper action server ready')

    def _get_moveit2(self, arm: str):
        """Return the gripper MoveIt2 interface for the requested arm.

        arm: '' -> single-arm group 'gripper'; 'left'/'right' -> 'left_gripper'
             / 'right_gripper'. Returns None if arm is not recognized.
        """
        if arm not in ('', 'left', 'right'):
            return None
        if arm not in self._moveit2_by_arm:
            prefix = f'{arm}_' if arm else ''
            group = f'{arm}_gripper' if arm else soa_robot.MOVE_GROUP_GRIPPER
            m = MoveIt2(
                node=self,
                joint_names=soa_robot.gripper_joint_names(prefix),
                base_link_name=soa_robot.base_link_name(),
                end_effector_name=soa_robot.end_effector_name(prefix),
                group_name=group,
                callback_group=self._cb_group,
            )
            self._moveit2_by_arm[arm] = m
            for _ in range(30):
                if m.joint_state is not None:
                    break
                time.sleep(0.1)
            self.get_logger().info(
                f"Built gripper MoveIt2 interface for arm='{arm or 'single'}' (group '{group}')"
            )
        return self._moveit2_by_arm[arm]

    def _wait_until_executed(self, moveit2):
        """Wait for MoveIt2 execution without rclpy.spin_once() conflict."""
        while moveit2.query_state() != MoveIt2State.IDLE:
            time.sleep(0.1)
        return moveit2.motion_suceeded

    def _execute_callback(self, goal_handle):
        self.get_logger().info('Received Gripper goal')

        result = Gripper.Result()

        # --- Resolve which arm's gripper to drive ---
        arm = goal_handle.request.arm
        moveit2 = self._get_moveit2(arm)
        if moveit2 is None:
            goal_handle.abort()
            result.success = False
            result.message = f"Unknown arm '{arm}'. Use 'left', 'right', or '' (single-arm)."
            self.get_logger().warn(result.message)
            return result
        prefix = f'{arm}_' if arm else ''

        target_position = goal_handle.request.target_position
        self.get_logger().info(
            f"Target gripper position (arm='{arm or 'single'}'): {target_position}"
        )

        # Publish initial feedback
        feedback = Gripper.Feedback()
        feedback.current_position = target_position
        goal_handle.publish_feedback(feedback)

        # Plan asynchronously (avoids rclpy.spin_once() inside executor callback)
        future = moveit2.plan_async(
            joint_positions=[target_position],
            joint_names=soa_robot.gripper_joint_names(prefix),
        )
        if future is None:
            goal_handle.abort()
            result.success = False
            result.message = 'Planning failed: could not get plan future'
            self.get_logger().error(result.message)
            return result

        while not future.done():
            time.sleep(0.1)

        trajectory = moveit2.get_trajectory(future)
        if trajectory is None:
            goal_handle.abort()
            result.success = False
            result.message = 'Planning failed: no trajectory returned'
            self.get_logger().error(result.message)
            return result

        moveit2.execute(trajectory)
        success = self._wait_until_executed(moveit2)

        # Publish final feedback
        feedback.current_position = target_position
        goal_handle.publish_feedback(feedback)

        goal_handle.succeed()
        result.success = success
        result.message = f'Gripper moved to position {target_position:.4f}'
        self.get_logger().info(result.message)
        return result


def main(args=None):
    rclpy.init(args=args)

    node = GripperServer()

    # Use MultiThreadedExecutor for pymoveit2 concurrent callbacks
    executor = MultiThreadedExecutor(2)
    executor.add_node(node)

    # Wait for initialization
    time.sleep(1.0)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
