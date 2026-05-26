#!/usr/bin/env python3
"""
bottle_depth_node — drop-in replacement for yolo_ros's detect_3d_node tailored
to upright bottles on a table.

Why this exists
---------------
The stock detect_3d_node estimates each detection's depth from the *mode of
the histogram of depths across the entire 2D bbox*. For a thin upright bottle
the bbox contains lots of table/background pixels that are farther than the
bottle, so the mode often lands on the table and the reported Z is too large.
Since lateral 3D coordinates are computed as `(u-cx) * Z / fx`, an inflated Z
magnifies the lateral position symmetrically — left bottles drift left, right
bottles drift right.

Strategy
--------
For each detection bbox we keep only the *nearest* fraction of valid depth
pixels (default top 10%). The bottle, being closer than the table, dominates
that subset. We back-project the 2D bbox center using the median of those
nearest depths, then transform into `target_frame` via TF — mirroring
detect_3d_node's published topic so downstream nodes need no changes.

Topics
------
Subscribes:
    detections   yolo_msgs/DetectionArray  (2D output of yolo_ros yolo_node)
    depth_image  sensor_msgs/Image         (aligned-to-color depth)
    depth_info   sensor_msgs/CameraInfo    (aligned-to-color camera_info)

Publishes:
    detections_3d  yolo_msgs/DetectionArray  (bbox3d filled, in target_frame)

Parameters
----------
target_frame              str    "base_link"
depth_image_units_divisor int    1000           mm → m for 16UC1 depth images
nearest_fraction          float  0.10           keep this fraction of bbox depths
min_samples               int    5              minimum nearest-pixel count
"""

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from yolo_msgs.msg import BoundingBox3D, DetectionArray

import message_filters


class BottleDepthNode(Node):

    def __init__(self):
        super().__init__('bottle_depth_node')

        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('depth_image_units_divisor', 1000)
        self.declare_parameter('nearest_fraction', 0.10)
        self.declare_parameter('min_samples', 5)
        self.declare_parameter(
            'depth_image_reliability', QoSReliabilityPolicy.BEST_EFFORT
        )
        self.declare_parameter(
            'depth_info_reliability', QoSReliabilityPolicy.BEST_EFFORT
        )

        self.target_frame = (
            self.get_parameter('target_frame').get_parameter_value().string_value
        )
        self.depth_units_divisor = (
            self.get_parameter('depth_image_units_divisor')
            .get_parameter_value().integer_value
        )
        self.nearest_fraction = float(
            self.get_parameter('nearest_fraction')
            .get_parameter_value().double_value
        )
        self.min_samples = int(
            self.get_parameter('min_samples')
            .get_parameter_value().integer_value
        )

        depth_qos = QoSProfile(
            reliability=self.get_parameter('depth_image_reliability')
            .get_parameter_value().integer_value,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        info_qos = QoSProfile(
            reliability=self.get_parameter('depth_info_reliability')
            .get_parameter_value().integer_value,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )

        self.cv_bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._pub = self.create_publisher(
            DetectionArray, 'detections_3d', 10
        )

        self._depth_sub = message_filters.Subscriber(
            self, Image, 'depth_image', qos_profile=depth_qos
        )
        self._info_sub = message_filters.Subscriber(
            self, CameraInfo, 'depth_info', qos_profile=info_qos
        )
        self._det_sub = message_filters.Subscriber(
            self, DetectionArray, 'detections'
        )

        self._sync = message_filters.ApproximateTimeSynchronizer(
            (self._depth_sub, self._info_sub, self._det_sub), 10, 0.5
        )
        self._sync.registerCallback(self._on_detections)

        self.get_logger().info(
            f'bottle_depth_node ready — target_frame="{self.target_frame}", '
            f'nearest_fraction={self.nearest_fraction:.2f}, '
            f'depth_units_divisor={self.depth_units_divisor}'
        )

    def _on_detections(self, depth_msg, info_msg, det_msg):
        out = DetectionArray()
        out.header = det_msg.header

        if not det_msg.detections:
            self._pub.publish(out)
            return

        transform = self._lookup_transform(info_msg.header.frame_id)
        if transform is None:
            return
        translation, rotation = transform

        try:
            depth = self.cv_bridge.imgmsg_to_cv2(
                depth_msg, desired_encoding='passthrough'
            )
        except Exception as exc:
            self.get_logger().warn(f'cv_bridge failed: {exc}',
                                   throttle_duration_sec=2.0)
            return

        k = info_msg.k
        fx, fy, cx, cy = k[0], k[4], k[2], k[5]
        if fx == 0 or fy == 0:
            self.get_logger().warn('camera_info has zero focal length',
                                   throttle_duration_sec=5.0)
            return

        h, w = depth.shape[:2]

        for det in det_msg.detections:
            bbox3d = self._compute_bbox3d(
                det, depth, h, w, fx, fy, cx, cy
            )
            if bbox3d is None:
                continue

            # Transform into target_frame
            pos = np.array([
                bbox3d.center.position.x,
                bbox3d.center.position.y,
                bbox3d.center.position.z,
            ])
            pos_t = _qv_mult(rotation, pos) + translation
            bbox3d.center.position.x = float(pos_t[0])
            bbox3d.center.position.y = float(pos_t[1])
            bbox3d.center.position.z = float(pos_t[2])

            # Size: rotation only, take abs to stay positive
            size = _qv_mult(rotation, np.array([
                bbox3d.size.x, bbox3d.size.y, bbox3d.size.z
            ]))
            bbox3d.size.x = float(abs(size[0]))
            bbox3d.size.y = float(abs(size[1]))
            bbox3d.size.z = float(abs(size[2]))

            bbox3d.frame_id = self.target_frame
            det.bbox3d = bbox3d
            out.detections.append(det)

        self._pub.publish(out)

    def _compute_bbox3d(self, det, depth, h, w, fx, fy, cx, cy):
        """Return BoundingBox3D in *camera* frame, or None on failure."""
        center_u = int(det.bbox.center.position.x)
        center_v = int(det.bbox.center.position.y)
        size_u = int(det.bbox.size.x)
        size_v = int(det.bbox.size.y)

        u_min = max(center_u - size_u // 2, 0)
        u_max = min(center_u + size_u // 2, w - 1)
        v_min = max(center_v - size_v // 2, 0)
        v_max = min(center_v + size_v // 2, h - 1)
        if u_max <= u_min or v_max <= v_min:
            return None

        roi = depth[v_min:v_max, u_min:u_max].astype(np.float64)
        roi = roi / self.depth_units_divisor  # to meters

        valid = roi[(roi > 0) & np.isfinite(roi)]
        if valid.size == 0:
            return None

        # Keep the nearest N% — bottle is the closest thing in the bbox.
        n_keep = max(self.min_samples, int(valid.size * self.nearest_fraction))
        n_keep = min(n_keep, valid.size)
        nearest = np.partition(valid, n_keep - 1)[:n_keep]
        z = float(np.median(nearest))
        if not np.isfinite(z) or z <= 0:
            return None

        # Back-project the 2D bbox center to camera-frame XYZ.
        x = z * (center_u - cx) / fx
        y = z * (center_v - cy) / fy

        # Approximate physical bbox size from pixel size and depth.
        sx = abs(size_u * z / fx)
        sy = abs(size_v * z / fy)
        sz = float(max(np.percentile(nearest, 90) - np.percentile(nearest, 10),
                       0.02))

        msg = BoundingBox3D()
        msg.center.position.x = x
        msg.center.position.y = y
        msg.center.position.z = z
        msg.size.x = sx
        msg.size.y = sy
        msg.size.z = sz
        return msg

    def _lookup_transform(self, source_frame):
        try:
            tf: TransformStamped = self.tf_buffer.lookup_transform(
                self.target_frame, source_frame, rclpy.time.Time()
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'TF "{source_frame}" -> "{self.target_frame}" failed: {exc}',
                throttle_duration_sec=2.0,
            )
            return None
        t = tf.transform.translation
        r = tf.transform.rotation
        return (
            np.array([t.x, t.y, t.z]),
            np.array([r.w, r.x, r.y, r.z]),
        )


def _qv_mult(q, v):
    """Rotate vector v by quaternion q=[w,x,y,z]."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    qvec = q[1:]
    uv = np.cross(qvec, v)
    uuv = np.cross(qvec, uv)
    return v + 2 * (uv * q[0] + uuv)


def main(args=None):
    rclpy.init(args=args)
    node = BottleDepthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
