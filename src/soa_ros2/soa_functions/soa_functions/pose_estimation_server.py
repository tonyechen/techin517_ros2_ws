#!/usr/bin/env python3
"""
Action server that estimates the 3D pose of a named drink/shooter bottle
from YOLO 3D detections.

Subscribes:
    /yolo/detections_3d  (yolo_msgs/DetectionArray)

Action:
    estimate_shooter_pose (soa_interfaces/action/EstimateShooterPose)

For each goal, the server collects detections for a short window, filters by
class_name == requested shooter, and returns the highest-confidence match's
pose (bbox3d.center) along with its reference frame (bbox3d.frame_id).

Usage:
    ros2 run soa_functions pose_estimation_server
"""

import time
from threading import Lock

import rclpy
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from yolo_msgs.msg import DetectionArray
from soa_interfaces.action import EstimateShooterPose


SUPPORTED_SHOOTERS = {
    'coke', 'gin', 'ginger_beer', 'orange_juice',
    'tequila', 'tonic_water', 'vodka', 'whiskey',
}

COLLECTION_WINDOW_SEC = 2.0  # how long to accumulate detections per goal
FEEDBACK_PERIOD_SEC = 0.2


class PoseEstimationServer(Node):

    def __init__(self):
        super().__init__('pose_estimation_server')

        self.declare_parameter('detections_topic', '/yolo/detections_3d')
        self.declare_parameter('collection_window_sec', COLLECTION_WINDOW_SEC)

        self._cb_group = ReentrantCallbackGroup()
        self._lock = Lock()
        self._buffer: list = []
        self._collecting = False

        detections_topic = (
            self.get_parameter('detections_topic').get_parameter_value().string_value
        )
        self.create_subscription(
            DetectionArray,
            detections_topic,
            self._detections_callback,
            10,
            callback_group=self._cb_group,
        )

        self._action_server = ActionServer(
            self,
            EstimateShooterPose,
            'estimate_shooter_pose',
            self._execute_callback,
            callback_group=self._cb_group,
        )

        self.get_logger().info(
            f'PoseEstimation action server ready '
            f'(subscribed to {detections_topic})'
        )

    def _detections_callback(self, msg: DetectionArray):
        if not self._collecting:
            return
        with self._lock:
            self._buffer.extend(msg.detections)

    def _execute_callback(self, goal_handle):
        shooter_name = goal_handle.request.shooter_name
        result = EstimateShooterPose.Result()

        if shooter_name not in SUPPORTED_SHOOTERS:
            goal_handle.abort()
            result.success = False
            result.message = (
                f'Unknown shooter "{shooter_name}". '
                f'Valid options: {sorted(SUPPORTED_SHOOTERS)}'
            )
            self.get_logger().error(result.message)
            return result

        window = (
            self.get_parameter('collection_window_sec')
            .get_parameter_value().double_value
        )

        # Start collecting; clear any leftover buffer
        with self._lock:
            self._buffer = []
        self._collecting = True
        self.get_logger().info(
            f'Collecting detections for "{shooter_name}" ({window:.1f}s window)'
        )

        deadline = time.time() + window
        while time.time() < deadline:
            time.sleep(FEEDBACK_PERIOD_SEC)
            with self._lock:
                n = len(self._buffer)
            feedback = EstimateShooterPose.Feedback()
            feedback.frames_observed = n
            goal_handle.publish_feedback(feedback)

        self._collecting = False
        with self._lock:
            detections = list(self._buffer)
            self._buffer = []

        matches = [d for d in detections if d.class_name == shooter_name]
        if not matches:
            goal_handle.abort()
            result.success = False
            result.message = (
                f'No detections of "{shooter_name}" observed in {window:.1f}s '
                f'({len(detections)} other detections seen)'
            )
            self.get_logger().warn(result.message)
            return result

        best = max(matches, key=lambda d: d.score)

        result.success = True
        result.message = (
            f'Found "{shooter_name}" (score={best.score:.3f}) '
            f'from {len(matches)} match(es)'
        )
        result.pose = best.bbox3d.center
        result.frame_id = best.bbox3d.frame_id
        result.confidence = float(best.score)
        goal_handle.succeed()
        self.get_logger().info(result.message)
        return result


def main(args=None):
    rclpy.init(args=args)
    node = PoseEstimationServer()
    executor = MultiThreadedExecutor(2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
