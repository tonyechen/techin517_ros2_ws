#!/usr/bin/env python3
"""
Shooter bottle pose estimator node.

Subscribes to YOLO 3D detections (output of yolo_ros detect_3d_node), filters
for shooter bottles by class name, transforms the 3D bounding-box center from
the camera frame to the robot base_link frame via TF2, then publishes an
approach pose that is offset half an inch (12.7 mm) inward along the Y axis so
the gripper stops just in front of the bottle rather than inside it.

Published topics
----------------
~/shooter_approach_pose  (geometry_msgs/PoseStamped)
    Best-candidate approach pose in base_link frame. Latched; updated on every
    detection frame that contains at least one qualifying detection.

~/shooter_poses  (geometry_msgs/PoseArray)
    Approach poses for *all* qualifying detections in a single frame.

Services
--------
~/approach_shooter  (std_srvs/Trigger)
    Send the latest approach pose to the move_to_pose action server.  Returns
    immediately (fire-and-forget); result is logged when the action completes.

Parameters
----------
target_class        (str,   default "shooter")   YOLO class name to track.
base_frame          (str,   default "base_link")  Robot planning frame.
approach_offset_y   (float, default 0.0127)       Standoff distance in metres
                                                   (half inch = 0.0127 m).
min_confidence      (float, default 0.5)          Minimum YOLO detection score.
detections_topic    (str,   default "detections_3d") Input DetectionArray topic.
move_to_pose_action (str,   default "move_to_pose")  MoveToPose action name.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

import tf2_ros
import tf2_geometry_msgs  # noqa: F401 – registers PoseStamped transform support

from geometry_msgs.msg import PoseArray, PoseStamped
from std_srvs.srv import Trigger

from yolo_msgs.msg import DetectionArray
from soa_interfaces.action import MoveToPose

HALF_INCH_M = 0.0127  # metres


class ShooterPoseEstimator(Node):

    def __init__(self):
        super().__init__('shooter_pose_estimator')

        # --- Parameters ---
        self.declare_parameter('target_class', 'vodka')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('approach_offset_y', HALF_INCH_M)
        self.declare_parameter('min_confidence', 0.5)
        self.declare_parameter('detections_topic', 'detections_3d')
        self.declare_parameter('move_to_pose_action', 'move_to_pose')

        # --- TF2 ---
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # --- State ---
        self._latest_approach_pose: PoseStamped | None = None

        # --- Subscriber ---
        detections_topic = (
            self.get_parameter('detections_topic')
            .get_parameter_value().string_value
        )
        self._detection_sub = self.create_subscription(
            DetectionArray,
            detections_topic,
            self._detection_callback,
            10,
        )

        # --- Publishers ---
        self._approach_pub = self.create_publisher(
            PoseStamped,
            '~/shooter_approach_pose',
            10,
        )
        self._all_poses_pub = self.create_publisher(
            PoseArray,
            '~/shooter_poses',
            10,
        )

        # --- Service: trigger approach ---
        self._trigger_srv = self.create_service(
            Trigger,
            '~/approach_shooter',
            self._trigger_callback,
        )

        # --- Action client for MoveToPose ---
        action_name = (
            self.get_parameter('move_to_pose_action')
            .get_parameter_value().string_value
        )
        self._move_client = ActionClient(self, MoveToPose, action_name)

        self.get_logger().info(
            f'ShooterPoseEstimator ready — listening on "{detections_topic}"'
        )

    # ------------------------------------------------------------------
    # Detection callback
    # ------------------------------------------------------------------

    def _detection_callback(self, msg: DetectionArray) -> None:
        """Process one DetectionArray frame and publish approach poses."""
        target_class = (
            self.get_parameter('target_class').get_parameter_value().string_value
        )
        min_conf = (
            self.get_parameter('min_confidence').get_parameter_value().double_value
        )
        base_frame = (
            self.get_parameter('base_frame').get_parameter_value().string_value
        )
        offset_y = (
            self.get_parameter('approach_offset_y').get_parameter_value().double_value
        )

        # Filter by class name and confidence score
        candidates = [
            d for d in msg.detections
            if d.class_name == target_class and d.score >= min_conf
        ]
        if not candidates:
            return

        pose_array = PoseArray()
        pose_array.header.stamp = msg.header.stamp
        pose_array.header.frame_id = base_frame

        best_pose: PoseStamped | None = None
        best_score = -1.0

        for det in candidates:
            source_frame = det.bbox3d.frame_id or msg.header.frame_id
            if not source_frame:
                self.get_logger().warn(
                    'Detection has no frame_id; skipping', throttle_duration_sec=5.0
                )
                continue

            # Build PoseStamped from the 3D bounding-box centre
            ps_cam = PoseStamped()
            ps_cam.header.stamp = msg.header.stamp
            ps_cam.header.frame_id = source_frame
            ps_cam.pose = det.bbox3d.center

            # Transform to robot planning frame
            try:
                ps_base = self._tf_buffer.transform(
                    ps_cam,
                    base_frame,
                    timeout=rclpy.duration.Duration(seconds=0.1),
                )
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
            ) as exc:
                self.get_logger().warn(
                    f'TF transform failed: {exc}', throttle_duration_sec=2.0
                )
                continue

            # Apply standoff: pull back half an inch along Y so the gripper
            # stops in front of the bottle rather than colliding with it.
            ps_base.pose.position.y -= offset_y

            pose_array.poses.append(ps_base.pose)

            if det.score > best_score:
                best_score = det.score
                best_pose = ps_base

        if best_pose is None:
            return  # all transforms failed

        self._latest_approach_pose = best_pose
        self._approach_pub.publish(best_pose)
        self._all_poses_pub.publish(pose_array)

        pos = best_pose.pose.position
        self.get_logger().info(
            f'Approach pose updated — x={pos.x:.3f} y={pos.y:.3f} z={pos.z:.3f} '
            f'(score={best_score:.2f})',
            throttle_duration_sec=1.0,
        )

    # ------------------------------------------------------------------
    # Service: trigger approach motion
    # ------------------------------------------------------------------

    def _trigger_callback(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """Fire-and-forget: send the latest approach pose to MoveToPose."""
        if self._latest_approach_pose is None:
            response.success = False
            response.message = 'No shooter detection available yet'
            self.get_logger().warn(response.message)
            return response

        if not self._move_client.wait_for_server(timeout_sec=2.0):
            response.success = False
            response.message = 'MoveToPose action server not available'
            self.get_logger().error(response.message)
            return response

        goal = MoveToPose.Goal()
        goal.target_pose = self._latest_approach_pose.pose
        goal.frame_id = self._latest_approach_pose.header.frame_id

        pos = goal.target_pose.position
        self.get_logger().info(
            f'Sending approach goal: x={pos.x:.3f} y={pos.y:.3f} z={pos.z:.3f}'
        )

        # Async send so the service returns immediately
        send_future = self._move_client.send_goal_async(
            goal, feedback_callback=self._feedback_callback
        )
        send_future.add_done_callback(self._goal_response_callback)

        response.success = True
        response.message = 'Approach motion started'
        return response

    def _feedback_callback(self, feedback_msg) -> None:
        dist = feedback_msg.feedback.distance_to_goal
        if dist >= 0.0:
            self.get_logger().debug(f'Distance to goal: {dist:.4f} m')

    def _goal_response_callback(self, future) -> None:
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('MoveToPose goal was rejected')
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._result_callback)

    def _result_callback(self, future) -> None:
        result = future.result().result
        if result.success:
            self.get_logger().info(f'Approach succeeded: {result.message}')
        else:
            self.get_logger().error(f'Approach failed: {result.message}')


def main(args=None):
    rclpy.init(args=args)
    node = ShooterPoseEstimator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
