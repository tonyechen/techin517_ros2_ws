#!/usr/bin/env python3
"""
MoveToPose action server for the SOA 5-DOF arm.

Uses pymoveit2 to plan and execute IK-based motion to a target pose.
Implements a fallback strategy for the 5-DOF arm:
  1. Attempt full pose (position + orientation)
  2. Fall back to full pose with relaxed orientation tolerance
  3. Fall back to position-only IK if both full-pose attempts fail

Usage:
    ros2 run soa_functions move_to_pose_server
"""

import math
import time
from threading import Thread

import rclpy
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

import tf2_ros
import tf2_geometry_msgs  # noqa: F401 – registers PoseStamped transform support

from pymoveit2 import MoveIt2, MoveIt2State

from geometry_msgs.msg import PoseStamped
from soa_interfaces.action import MoveToPose
from soa_functions import soa_robot


class MoveToPoseServer(Node):

    def __init__(self):
        super().__init__('move_to_pose_server')

        # Declare configurable parameters
        self.declare_parameter('max_velocity', 0.5)
        self.declare_parameter('max_acceleration', 0.5)
        self.declare_parameter('tolerance_position', 0.01)
        self.declare_parameter('tolerance_orientation', 0.1)
        self.declare_parameter('tolerance_orientation_relaxed', 0.5)
        self.declare_parameter('num_planning_attempts', 5)
        self.declare_parameter('allowed_planning_time', 3.0)
        self.declare_parameter('max_reach', 0.6)
        # Minimum fraction of a Cartesian straight-line path that must be
        # solvable for the move to be accepted (0.0-1.0). 5-DOF arms may not
        # complete 100%; lower this if straight-line inserts get rejected.
        self.declare_parameter('cartesian_fraction_threshold', 0.5)

        # Callback group for pymoveit2 (must be reentrant)
        self._cb_group = ReentrantCallbackGroup()

        # TF2 for optional frame transforms when frame_id != base_link
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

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
        self._cartesian_fraction_threshold = (
            self.get_parameter('cartesian_fraction_threshold')
            .get_parameter_value().double_value
        )

        # One MoveIt2 interface per arm, built on first use so we never
        # construct a planning group the running move_group lacks.
        # Keys: '' (single-arm), 'left', 'right'.
        self._moveit2_by_arm = {}

        # Create action server
        self._action_server = ActionServer(
            self,
            MoveToPose,
            'move_to_pose',
            self._execute_callback,
            callback_group=self._cb_group,
        )

        self.get_logger().info('MoveToPose action server ready')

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

    def _wait_and_publish_feedback(self, moveit2, goal_handle, target_position):
        """Wait for MoveIt2 execution, publishing feedback each iteration."""
        while moveit2.query_state() != MoveIt2State.IDLE:
            self._publish_feedback(moveit2, goal_handle, target_position)
            time.sleep(0.1)
        # One final feedback at rest
        self._publish_feedback(moveit2, goal_handle, target_position)
        return moveit2.motion_suceeded

    def _plan_and_execute(self, moveit2, goal_handle, position, quat_xyzw=None,
                          tol_pos=0.01, tol_orient=0.1,
                          planning_time=None, cartesian=False) -> bool:
        """Plan and execute a single motion attempt. Returns True on success.

        When `cartesian` is True, plan a straight-line Cartesian path to the
        target pose (holds the end-effector on a line, so a same-Z/same-
        orientation target produces a purely horizontal move with no dip).
        """
        base_time = self._default_planning_time
        moveit2.allowed_planning_time = (
            planning_time if planning_time is not None else base_time
        )
        moveit2.clear_goal_constraints()

        kwargs = dict(
            position=position,
            tolerance_position=tol_pos,
            start_joint_state=moveit2.joint_state,
        )
        if quat_xyzw is not None:
            kwargs['quat_xyzw'] = quat_xyzw
            kwargs['tolerance_orientation'] = tol_orient
        if cartesian:
            kwargs['cartesian'] = True

        future = moveit2.plan_async(**kwargs)
        if future is None:
            return False

        while not future.done():
            time.sleep(0.1)

        trajectory = moveit2.get_trajectory(
            future,
            cartesian=cartesian,
            cartesian_fraction_threshold=(
                self._cartesian_fraction_threshold if cartesian else 0.0
            ),
        )
        if trajectory is None:
            return False

        moveit2.execute(trajectory)
        return self._wait_and_publish_feedback(moveit2, goal_handle, position)

    def _execute_callback(self, goal_handle):
        self.get_logger().info('Received MoveToPose goal')

        tol_pos = (
            self.get_parameter('tolerance_position')
            .get_parameter_value().double_value
        )
        tol_orient = (
            self.get_parameter('tolerance_orientation')
            .get_parameter_value().double_value
        )
        tol_orient_relaxed = (
            self.get_parameter('tolerance_orientation_relaxed')
            .get_parameter_value().double_value
        )
        planning_time = (
            self.get_parameter('allowed_planning_time')
            .get_parameter_value().double_value
        )
        max_reach = (
            self.get_parameter('max_reach')
            .get_parameter_value().double_value
        )

        result = MoveToPose.Result()

        # --- Resolve which arm to drive ---
        arm = goal_handle.request.arm
        moveit2 = self._get_moveit2(arm)
        if moveit2 is None:
            goal_handle.abort()
            result.success = False
            result.message = f"Unknown arm '{arm}'. Use 'left', 'right', or '' (single-arm)."
            self.get_logger().warn(result.message)
            return result
        self.get_logger().info(f"Planning for arm='{arm or 'single'}'")

        # --- Extract target pose from goal ---
        target_pose = goal_handle.request.target_pose
        frame_id = goal_handle.request.frame_id

        # Transform to base_link if the caller supplied a different frame
        base_frame = soa_robot.base_link_name()
        if frame_id and frame_id != base_frame:
            ps = PoseStamped()
            ps.header.frame_id = frame_id
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.pose = target_pose
            try:
                ps_base = self._tf_buffer.transform(
                    ps,
                    base_frame,
                    timeout=rclpy.duration.Duration(seconds=0.5),
                )
                target_pose = ps_base.pose
            except Exception as exc:
                goal_handle.abort()
                result.success = False
                result.message = f'TF transform from "{frame_id}" to "{base_frame}" failed: {exc}'
                self.get_logger().error(result.message)
                return result

        position = [
            target_pose.position.x,
            target_pose.position.y,
            target_pose.position.z,
        ]
        quat_xyzw = [
            target_pose.orientation.x,
            target_pose.orientation.y,
            target_pose.orientation.z,
            target_pose.orientation.w,
        ]

        # --- Pre-flight validation ---
        dist = math.sqrt(sum(p ** 2 for p in position))
        if dist > max_reach:
            goal_handle.abort()
            result.success = False
            result.message = (
                f'Target distance {dist:.3f} m exceeds max_reach {max_reach:.3f} m'
            )
            self.get_logger().warn(result.message)
            return result

        quat_norm = math.sqrt(sum(q ** 2 for q in quat_xyzw))
        if abs(quat_norm - 1.0) > 0.01:
            goal_handle.abort()
            result.success = False
            result.message = (
                f'Invalid orientation quaternion (norm={quat_norm:.4f}, expected ~1.0)'
            )
            self.get_logger().warn(result.message)
            return result

        cartesian = goal_handle.request.cartesian

        if cartesian:
            # Straight-line move: one attempt, orientation held. No position-only
            # fallback (that would abandon the straight path and could dip).
            attempts = [
                ('Cartesian straight-line (full pose)',
                 quat_xyzw, tol_pos, tol_orient, planning_time),
            ]
            success_messages = [
                'Reached target: cartesian straight-line',
            ]
        else:
            attempts = [
                # (label, quat_xyzw, tol_pos, tol_orient, planning_time)
                ('Attempt 1: full pose (tight)',
                 quat_xyzw, tol_pos, tol_orient, planning_time),
                ('Attempt 2: full pose (relaxed orientation)',
                 quat_xyzw, tol_pos, tol_orient_relaxed, planning_time),
                ('Attempt 3: position-only',
                 None, tol_pos * 2, None, planning_time + 2.0),
            ]

            success_messages = [
                'Reached target: full pose (tight)',
                'Reached target: full pose (relaxed orientation)',
                'Reached target: position-only IK (orientation ignored)',
            ]

        self.get_logger().info(
            f'Target position: {position}, orientation: {quat_xyzw}'
        )

        for i, (label,
                quaternion,
                tolerance_position,
                tolerance_orientation,
                plan_time) in enumerate(attempts):
            self.get_logger().info(label)
            success = self._plan_and_execute(
                moveit2,
                goal_handle,
                position,
                quat_xyzw=quaternion,
                tol_pos=tolerance_position,
                tol_orient=tolerance_orientation if tolerance_orientation is not None else tol_orient,
                planning_time=plan_time,
                cartesian=cartesian,
            )
            if success:
                goal_handle.succeed()
                result.success = True
                result.message = success_messages[i]
                self.get_logger().info(result.message)
                return result

            self.get_logger().warn(f'{label} — failed')

        # All attempts exhausted
        goal_handle.abort()
        result.success = False
        result.message = 'All planning attempts failed'
        self.get_logger().error(result.message)
        return result

    def _publish_feedback(self, moveit2, goal_handle, target_position):
        """Publish distance feedback from current EE pose to target."""
        feedback = MoveToPose.Feedback()
        try:
            # Use compute_fk_async() to avoid rclpy.spin_once() in compute_fk()
            fk_future = moveit2.compute_fk_async()
            if fk_future is not None:
                while not fk_future.done():
                    time.sleep(0.1)
                fk_result = moveit2.get_compute_fk_result(fk_future)
            else:
                fk_result = None

            if fk_result is not None:
                current = fk_result.pose.position
                dx = current.x - target_position[0]
                dy = current.y - target_position[1]
                dz = current.z - target_position[2]
                feedback.distance_to_goal = math.sqrt(dx**2 + dy**2 + dz**2)
            else:
                feedback.distance_to_goal = -1.0
        except Exception:
            feedback.distance_to_goal = -1.0
        goal_handle.publish_feedback(feedback)


def main(args=None):
    rclpy.init(args=args)

    node = MoveToPoseServer()

    # MultiThreadedExecutor required for pymoveit2 concurrent callbacks
    executor = MultiThreadedExecutor(2)
    executor.add_node(node)

    # Brief pause for MoveIt2 initialization
    time.sleep(1.0)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
