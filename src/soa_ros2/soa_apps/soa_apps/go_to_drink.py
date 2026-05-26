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

import math

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time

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

# Base (yaw=0) gripper orientation in base_link, wrist parallel to the ground:
#   - gripper_link -Z (tool tip) → base +X   → gripper points along +X.
#   - gripper_link -Y (jaw swing axis) → base +Z → jaws sweep the horizontal
#     base XY plane to grasp around a vertical bottle neck.
# The actual goal orientation is this rotated by yaw about base +Z so the
# gripper faces the bottle (see _horizontal_orientation). A pure yaw about the
# vertical axis keeps the wrist horizontal for any direction.
GRASP_ORIENTATION = (0.5, -0.5, -0.5, 0.5)  # (qx, qy, qz, qw)


def quat_mul(a, b):
    """Hamilton product a ⊗ b of two (x, y, z, w) quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


class GoToDrink(Node):

    def __init__(self):
        super().__init__('go_to_drink')
        self.declare_parameter('shooter_name', '')
        self.declare_parameter('base_frame', DEFAULT_BASE_FRAME)
        # Which arm to drive: 'left', 'right', or '' for the single-arm config.
        self.declare_parameter('arm', '')
        # TF frame of the target arm's base link. The radial offset is computed
        # toward this frame's origin. Empty -> derived from `arm`
        # ('left'->left_base_link, 'right'->right_base_link); for the single-arm
        # config it falls back to base_frame's origin.
        self.declare_parameter('arm_base_frame', '')
        # Radial standoff in meters along the XY direction from the bottle
        # back toward the target arm's base link. offset = 0.13 puts the gripper
        # 13 cm closer to that base than the bottle, on the line between them.
        self.declare_parameter('offset', 0.11)
        self.declare_parameter('z_offset', -0.08)

        self._base_frame = (
            self.get_parameter('base_frame').get_parameter_value().string_value
        )
        self._offset = (
            self.get_parameter('offset').get_parameter_value().double_value
        )
        self._z_offset = (
            self.get_parameter('z_offset').get_parameter_value().double_value
        )
        self._arm = (
            self.get_parameter('arm').get_parameter_value().string_value
        )
        self._arm_base_frame = (
            self.get_parameter('arm_base_frame').get_parameter_value().string_value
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

    def _target_arm_base_frame(self) -> str:
        """TF frame of the target arm's base link.

        Explicit `arm_base_frame` param wins; otherwise derive from `arm`
        ('left'->left_base_link, 'right'->right_base_link). For the single-arm
        config (arm == '') the arm base is the planning base itself, so we
        return base_frame and the offset points at its origin (legacy behavior).
        """
        if self._arm_base_frame:
            return self._arm_base_frame
        if self._arm in ('left', 'right'):
            return f'{self._arm}_base_link'
        return self._base_frame

    def _arm_base_xy(self):
        """XY of the target arm's base-link origin, expressed in base_frame.

        Returns (0.0, 0.0) for the single-arm case or if the lookup fails, which
        reproduces the original 'pull toward base_frame origin' behavior.
        """
        arm_frame = self._target_arm_base_frame()
        if arm_frame == self._base_frame:
            return 0.0, 0.0
        try:
            tf = self._tf_buffer.lookup_transform(
                self._base_frame, arm_frame, Time(), timeout=Duration(seconds=2.0),
            )
            return tf.transform.translation.x, tf.transform.translation.y
        except Exception as e:
            self.get_logger().warn(
                f'Could not look up "{arm_frame}" in "{self._base_frame}": {e}. '
                'Falling back to base_frame origin for the radial offset.'
            )
            return 0.0, 0.0

    def _horizontal_orientation(self, yaw: float):
        """GRASP_ORIENTATION rotated by `yaw` about base +Z.

        A pure yaw about the vertical axis maps a horizontal frame to a
        horizontal frame, so the wrist stays parallel to the ground for any
        yaw. `yaw` is measured from base +X.
        """
        s, c = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        return quat_mul((0.0, 0.0, s, c), GRASP_ORIENTATION)

    def build_target_pose(self, pose_in_base: Pose):
        """
        Build the end-effector goal pose:
            position.xy = bottle XY pulled `offset` meters along the line
                          toward the target arm's base-link origin.
            position.z  = bottle z minus z_offset.
            orientation = GRASP_ORIENTATION yawed about base +Z so the gripper
                          points from the arm base toward the bottle, wrist
                          parallel to the ground.
        """
        bx, by = pose_in_base.position.x, pose_in_base.position.y
        ax, ay = self._arm_base_xy()
        # Vector from the bottle toward the arm base, in the XY plane.
        vx, vy = ax - bx, ay - by
        d = (vx * vx + vy * vy) ** 0.5
        if d > 1e-6:
            tx = bx + self._offset * vx / d
            ty = by + self._offset * vy / d
            # Gripper yaw points the opposite way: from the arm base toward the
            # bottle (matches what shoulder_pan does, so full-pose IK succeeds).
            yaw = math.atan2(-vy, -vx)
        else:
            tx, ty = bx, by
            yaw = 0.0

        qx, qy, qz, qw = self._horizontal_orientation(yaw)

        target = Pose()
        target.position.x = tx
        target.position.y = ty
        target.position.z = pose_in_base.position.z - self._z_offset
        target.orientation.x = qx
        target.orientation.y = qy
        target.orientation.z = qz
        target.orientation.w = qw
        return target

    def send_move_to_pose(self, target_pose: Pose) -> bool:
        goal = MoveToPose.Goal()
        goal.target_pose = target_pose
        goal.frame_id = self._base_frame
        goal.arm = self._arm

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
            f'(radial offset={self._offset:.3f} m toward {self._target_arm_base_frame()}, '
            f'z_offset={self._z_offset:.3f} m; wrist parallel to ground)'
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
