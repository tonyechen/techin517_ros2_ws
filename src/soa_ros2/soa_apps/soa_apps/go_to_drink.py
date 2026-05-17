#!/usr/bin/env python3
"""
Locate a named drink via YOLO 3D and move the arm to it.

Pipeline:
  1. Ask `estimate_shooter_pose` for the bottle's 3D pose (from /yolo/detections_3d).
  2. Transform the pose into the follower base frame.
  3. Build a target end-effector pose:
       - position: same as the detected bottle center
       - orientation: yaw rotation about base Z so the gripper faces the bottle
         in the horizontal plane (pitch = roll = 0). This keeps the wrist
         parallel to the ground.
  4. Send the pose to `move_to_pose` (IK + plan + execute via MoveIt).

Prerequisites:
    ros2 launch soa_moveit_config soa_moveit_bringup.launch.py
    ros2 run soa_functions move_to_pose_server
    ros2 run soa_functions pose_estimation_server
    # plus YOLO 3D detection pipeline publishing /yolo/detections_3d

Usage:
    ros2 run soa_apps go_to_drink --ros-args -p shooter_name:=coke
"""

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node

import tf2_ros
import tf2_geometry_msgs  # noqa: F401 – registers PoseStamped transform support

from geometry_msgs.msg import Pose, PoseStamped
from soa_interfaces.action import EstimateShooterPose, MoveToPose
from soa_functions import soa_robot


SUPPORTED_SHOOTERS = {
    'coke', 'gin', 'ginger_beer', 'orange_juice',
    'tequila', 'tonic_water', 'vodka', 'whiskey',
}

# Default matches soa_moveit_bringup (no namespace prefix). When running with
# soa_bringup the frames are 'follower/base_link' — override via ROS param.
DEFAULT_BASE_FRAME = soa_robot.base_link_name()

# Fixed gripper orientation in base_link: -90° pitch about base +Y followed
# by a -90° (clockwise) roll about base +X. Composed quaternion =
# q_roll_x(-pi/2) ⊗ q_pitch_y(-pi/2) = (-0.5, -0.5, 0.5, 0.5).
#
# Resulting axes (gripper_link expressed in base):
#   - gripper_link -Z (tool tip) → base +X   → gripper points forward,
#     wrist parallel to the ground.
#   - gripper_link -Y (jaw swing axis) → base +Z → jaws sweep in the
#     horizontal base XY plane to grasp around a vertical bottle neck.
GRASP_ORIENTATION = (0.5, -0.5, -0.5, 0.5)  # (qx, qy, qz, qw)


class GoToDrink(Node):

    def __init__(self):
        super().__init__('go_to_drink')
        self.declare_parameter('shooter_name', '')
        self.declare_parameter('base_frame', DEFAULT_BASE_FRAME)
        # Per-axis standoff in meters, SUBTRACTED from the detected bottle
        # position in base_frame. With the identity grasp orientation, +x is
        # forward toward the bottle, so x_offset = 0.15 puts the gripper
        # 15 cm in front of (closer to the robot than) the bottle.
        self.declare_parameter('x_offset', 0.15)
        self.declare_parameter('y_offset', 0.04)
        self.declare_parameter('z_offset', -0.07)

        self._base_frame = (
            self.get_parameter('base_frame').get_parameter_value().string_value
        )
        self._x_offset = (
            self.get_parameter('x_offset').get_parameter_value().double_value
        )
        self._y_offset = (
            self.get_parameter('y_offset').get_parameter_value().double_value
        )
        self._z_offset = (
            self.get_parameter('z_offset').get_parameter_value().double_value
        )

        self._pose_client = ActionClient(
            self, EstimateShooterPose, 'estimate_shooter_pose'
        )
        self._move_client = ActionClient(
            self, MoveToPose, 'move_to_pose'
        )

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

    def estimate_pose(self, shooter_name: str):
        goal = EstimateShooterPose.Goal()
        goal.shooter_name = shooter_name

        self.get_logger().info('Waiting for pose_estimation_server...')
        self._pose_client.wait_for_server()
        self.get_logger().info(f'Requesting pose estimate for "{shooter_name}"')

        send_future = self._pose_client.send_goal_async(
            goal, feedback_callback=self._pose_feedback_callback,
        )
        rclpy.spin_until_future_complete(self, send_future)
        gh = send_future.result()
        if not gh.accepted:
            self.get_logger().error('Pose estimation goal rejected')
            return None

        result_future = gh.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if not result.success:
            self.get_logger().error(f'Pose estimation failed: {result.message}')
            return None

        self.get_logger().info(
            f'Detected "{shooter_name}" at '
            f'({result.pose.position.x:.3f}, {result.pose.position.y:.3f}, '
            f'{result.pose.position.z:.3f}) in "{result.frame_id}" '
            f'(score={result.confidence:.3f})'
        )
        return result

    def _pose_feedback_callback(self, feedback_msg):
        self.get_logger().info(
            f'pose estimation: frames_observed={feedback_msg.feedback.frames_observed}'
        )

    def to_base_link(self, pose_result):
        """Transform the detected pose into the configured base frame using TF."""
        if pose_result.frame_id == self._base_frame:
            return pose_result.pose

        ps = PoseStamped()
        ps.header.frame_id = pose_result.frame_id
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose = pose_result.pose
        try:
            transformed = self._tf_buffer.transform(
                ps, self._base_frame, timeout=Duration(seconds=2.0),
            )
            return transformed.pose
        except Exception as e:
            self.get_logger().error(
                f'TF transform "{pose_result.frame_id}" -> "{self._base_frame}" failed: {e}'
            )
            return None

    def build_target_pose(self, pose_in_base: Pose):
        """
        Build the end-effector goal pose:
            position = detected bottle center minus (x_offset, y_offset, z_offset)
            orientation = GRASP_ORIENTATION (identity in base_link, wrist
                          parallel to ground, gripper pointing along base +X)
        """
        target = Pose()
        target.position.x = pose_in_base.position.x - self._x_offset
        target.position.y = pose_in_base.position.y - self._y_offset
        target.position.z = pose_in_base.position.z - self._z_offset
        target.orientation.x = GRASP_ORIENTATION[0]
        target.orientation.y = GRASP_ORIENTATION[1]
        target.orientation.z = GRASP_ORIENTATION[2]
        target.orientation.w = GRASP_ORIENTATION[3]
        return target

    def send_move_to_pose(self, target_pose: Pose) -> bool:
        goal = MoveToPose.Goal()
        goal.target_pose = target_pose
        goal.frame_id = self._base_frame

        self.get_logger().info('Waiting for move_to_pose_server...')
        self._move_client.wait_for_server()
        self.get_logger().info('Sending MoveToPose goal')

        send_future = self._move_client.send_goal_async(
            goal, feedback_callback=self._move_feedback_callback,
        )
        rclpy.spin_until_future_complete(self, send_future)
        gh = send_future.result()
        if not gh.accepted:
            self.get_logger().error('MoveToPose goal rejected')
            return False

        result_future = gh.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if result.success:
            self.get_logger().info(f'Move succeeded: {result.message}')
        else:
            self.get_logger().error(f'Move failed: {result.message}')
        return result.success

    def _move_feedback_callback(self, feedback_msg):
        self.get_logger().info(
            f'move: distance_to_goal={feedback_msg.feedback.distance_to_goal:.3f} m'
        )

    def run(self):
        shooter_name = self.get_parameter('shooter_name').value
        if not shooter_name:
            self.get_logger().error(
                'Provide a shooter_name parameter, e.g.\n'
                '  ros2 run soa_apps go_to_drink --ros-args -p shooter_name:=coke'
            )
            return
        if shooter_name not in SUPPORTED_SHOOTERS:
            self.get_logger().error(
                f'Unknown shooter "{shooter_name}". '
                f'Valid: {sorted(SUPPORTED_SHOOTERS)}'
            )
            return

        pose_result = self.estimate_pose(shooter_name)
        if pose_result is None:
            return

        pose_in_base = self.to_base_link(pose_result)
        if pose_in_base is None:
            return

        target_pose = self.build_target_pose(pose_in_base)
        self.get_logger().info(
            f'Target in {self._base_frame}: '
            f'pos=({target_pose.position.x:.3f}, {target_pose.position.y:.3f}, '
            f'{target_pose.position.z:.3f}) '
            f'(offsets x={self._x_offset:.3f}, y={self._y_offset:.3f}, '
            f'z={self._z_offset:.3f} m; wrist parallel to ground)'
        )

        self.send_move_to_pose(target_pose)


def main(args=None):
    rclpy.init(args=args)
    node = GoToDrink()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
