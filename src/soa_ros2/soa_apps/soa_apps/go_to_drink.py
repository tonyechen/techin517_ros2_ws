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

import csv
import math
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time

import tf2_ros
import tf2_geometry_msgs  # noqa: F401 – registers PoseStamped transform support

from rcl_interfaces.msg import ParameterDescriptor

from geometry_msgs.msg import Pose, PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from yolo_msgs.msg import DetectionArray
from soa_interfaces.action import (
    EstimateShooterPose, Gripper, MoveToJointStates, MoveToPose,
)
from soa_functions import soa_robot


SUPPORTED_SHOOTERS = {
    'coke', 'gin', 'ginger_beer', 'orange_juice',
    'tequila', 'tonic_water', 'vodka', 'whiskey',
}

# Mixers are served by the LEFT arm; everything else (the alcohols: vodka,
# tequila, gin, whiskey) by the RIGHT arm. Used when auto_arm is enabled.
MIXERS = {'coke', 'tonic_water', 'ginger_beer', 'orange_juice'}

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
        # Auto-select the arm from the drink (mixers -> left, alcohols -> right),
        # overriding the `arm` param. Use this on the bimanual stack.
        self.declare_parameter('auto_arm', False)
        # Radial standoff in meters along the XY direction from the bottle
        # back toward the target arm's base link. offset = 0.13 puts the gripper
        # 13 cm closer to that base than the bottle, on the line between them.
        # Numeric params use dynamic typing so they accept bare ints (e.g.
        # `-p wrist_up_deg:=12`) as well as floats (`12.0`).
        dyn = ParameterDescriptor(dynamic_typing=True)
        self.declare_parameter('offset', 0.11, dyn)
        self.declare_parameter('z_offset', -0.08, dyn)
        # --- Post-arrival grab sequence ----------------------------------- #
        # Joint deltas are in DEGREES, applied relative to the configuration the
        # arm reaches at the standoff. Tune signs/magnitudes on hardware; set a
        # value to 0 to skip that adjustment.
        #
        # Rotate shoulder_pan after reaching the bottle. Per-arm (arms are
        # identical, but the left wants a touch more): right -5.5, left -6.5.
        # The active value is selected by arm at run time.
        self.declare_parameter('right_pan_cw_deg', -5.5, dyn)
        self.declare_parameter('left_pan_cw_deg', -6.5, dyn)
        # Angle the wrist so the hand is level (negative tilts up on this rig).
        self.declare_parameter('wrist_up_deg', -12.0, dyn)
        # Approach: move the gripper straight in toward the bottle, horizontally
        # (constant Z, orientation held), by this many meters. Positive = outward
        # from the arm base (toward the bottle); negative backs away.
        self.declare_parameter('approach_dist', 0.04, dyn)
        # Retract distance after grabbing = this multiple of approach_dist,
        # straight back out along the same line (3x => 0.04 m in, 0.12 m out).
        self.declare_parameter('retract_multiplier', 3.0, dyn)
        # Phase C: when False, skip the hardcoded horizontal pull-back after
        # closing the gripper and flow STRAIGHT into pour/toss. The pour CSV's
        # first waypoint is a MoveIt joint-space plan, so it lifts the bottle up
        # and over the shelf rather than dragging it sideways. Pair with Phase B
        # centering (center_enable:=true) for the brittle-free grab pivot.
        self.declare_parameter('retract_after_grab', True)
        # Bottom-shelf handling: bottles detected with base-frame Z below this
        # threshold are treated as bottom-shelf (top ~0.16, bottom ~0.05). They
        # approach identically (same standoff, pan, level wrist), then lower
        # straight down by bottom_shelf_drop (wrist held horizontal) before the
        # gripper closes.
        self.declare_parameter('shelf_z_threshold', 0.10, dyn)
        self.declare_parameter('bottom_shelf_drop', 0.02, dyn)
        # Gripper joint targets (radians): open before approach, close on bottle.
        self.declare_parameter('gripper_open_pos', 0.6, dyn)
        self.declare_parameter('gripper_close_pos', -0.1745, dyn)
        # --- Pour & toss --------------------------------------------------- #
        # CSV of absolute joint configs played after the grab/retract. Empty ''
        # auto-selects by arm: left -> pour_and_toss_left.csv, otherwise
        # pour_and_toss_right.csv. Set a path to override.
        self.declare_parameter('csv_path', '')
        # Open the gripper to drop the bottle at this pose counted from the end.
        # Per-arm: right 6 (-> pose 9/14), left 5 (one pose later -> pose 9/13).
        # Set 0 to never open during the toss. Selected by arm at run time.
        self.declare_parameter('right_drop_pose_from_end', 6, dyn)
        self.declare_parameter('left_drop_pose_from_end', 5, dyn)
        # Gripper position used for that drop (radians).
        self.declare_parameter('drop_gripper_pos', 0.6, dyn)
        # --- Phase B: wrist-camera visual-servo centering ----------------- #
        # At the standoff, instead of the open-loop per-arm shoulder_pan nudge,
        # run a closed loop on a 2nd YOLO that watches the wrist camera: read the
        # bottle bbox, drive shoulder_pan (and optionally shoulder_lift) until the
        # bbox center sits on the image target, then approach. Enable with
        # center_enable:=true (needs the wrist YOLO publishing center_topic).
        self.declare_parameter('center_enable', False)
        # DetectionArray topic from the wrist YOLO, per arm (selected at run time
        # from the chosen arm). Point each at that arm's wrist image. Testing one
        # arm with a single 'wrist_yolo' node? Leave both at the default. Running
        # both arms at once? Launch two YOLO nodes and override these.
        self.declare_parameter('right_center_topic', '/wrist_yolo_right/detections')
        self.declare_parameter('left_center_topic', '/wrist_yolo_left/detections')
        # Comma-separated list of acceptable detection classes (servo on the
        # highest-scoring one at/above center_min_score). Centering only needs a
        # reliable box on the bottle, not the right label — and COCO labels
        # shooters inconsistently: glass bottles read as 'bottle', metallic ones
        # (e.g. Grey Goose) read as 'vase'. So accept both. Cylindrical mixers
        # can also read 'cup'.
        self.declare_parameter('center_class', 'bottle,vase')
        self.declare_parameter('center_min_score', 0.25, dyn)
        # Image target the bbox center is driven to, in pixels (image is
        # 640x480; default = geometric center). Tune to the grab sweet spot.
        self.declare_parameter('center_target_x', 320.0, dyn)
        self.declare_parameter('center_target_y', 240.0, dyn)
        # Done when |dx| and |dy| (px) are both within this tolerance. Kept loose
        # on purpose: the wrist detector jitters ~30-40px frame to frame and the
        # arm can't reliably hold sub-2deg corrections, so demanding tight
        # centering makes the loop thrash forever. Approximate alignment is the
        # goal — the post-center offset + open gripper absorb the rest.
        self.declare_parameter('center_tol_px', 50.0, dyn)
        # Proportional gains in DEGREES of joint move per pixel of error, and the
        # axis SIGNS (+1/-1). Signs depend on the camera mounting and must be
        # calibrated once on hardware (use stop_after:=probe — it nudges pan and
        # reports which way the bbox moved). Keep gains small; per-iter step is
        # clamped by center_max_step_deg.
        self.declare_parameter('center_gain_pan', 0.03, dyn)
        # Pan sign is per-arm (the bottle sits on opposite sides for each arm, so
        # the direction that centers it can differ). Calibrate each with
        # stop_after:=probe. Default +1 (the tuned right-arm value).
        self.declare_parameter('right_center_sign_pan', 1.0, dyn)
        self.declare_parameter('left_center_sign_pan', 1.0, dyn)
        self.declare_parameter('center_gain_lift', 0.03, dyn)
        self.declare_parameter('center_sign_lift', 1.0, dyn)
        # Also center vertically (dy -> shoulder_lift). Off = horizontal-only
        # (default; vertical is handled by the standoff Z and the lower step).
        self.declare_parameter('center_use_lift', False)
        self.declare_parameter('center_max_step_deg', 5.0, dyn)
        # Cap the TOTAL cumulative shoulder_pan correction during centering, so it
        # can't swing far enough to knock neighboring bottles. If the bottle needs
        # more than this to center, we stop at the cap and grab from there.
        self.declare_parameter('center_max_total_deg', 10.0, dyn)
        self.declare_parameter('center_max_iters', 6)
        # Per-iteration probe size (deg) used by stop_after:=probe to learn signs.
        self.declare_parameter('center_probe_deg', 4.0, dyn)
        # Upward bias (deg) added to the held shoulder_lift during centering, to
        # pre-compensate gravity sag the servo can't hold (the arm droops below
        # the commanded lift in the extended standoff pose). Negative RAISES the
        # EE on this rig, so use a negative value to counteract sag. Per-arm: the
        # left arm sags more. 0 = no bias.
        self.declare_parameter('right_center_lift_bias_deg', 0.0, dyn)
        self.declare_parameter('left_center_lift_bias_deg', -6.0, dyn)
        # Open-loop shoulder_pan nudge applied at the standoff BEFORE centering,
        # to swing the wrist camera so the bottle lands in frame (the overhead
        # standoff can sit too far to one side to see it). Per-arm. Rotating
        # shoulder_pan moves the gripper laterally (~0.5 cm/deg at this reach).
        # Default +5 (tuned right-arm value); calibrate the left similarly.
        self.declare_parameter('right_pre_center_pan_deg', 5.0, dyn)
        self.declare_parameter('left_pre_center_pan_deg', 5.0, dyn)
        # Open-loop shoulder_pan offset applied AFTER centering converges, before
        # the grab. The wrist camera is mounted off to the side of the gripper,
        # so once the bottle is centered in the IMAGE the GRIPPER is still offset
        # by the camera-gripper parallax; this nudge lines the gripper up. Per-arm
        # (default -5, tuned right-arm value; calibrate the left).
        self.declare_parameter('right_post_center_pan_deg', -5.0, dyn)
        # Left arm nudges LEFT after centering, same sign as the right (-5).
        self.declare_parameter('left_post_center_pan_deg', -5.0, dyn)
        # Centered grab: lower the gripper this many meters straight down before
        # leveling and opening — drops it alongside the bottle body.
        self.declare_parameter('center_lower_m', 0.01, dyn)
        # Centered grab: after opening, move the gripper this many meters forward
        # (horizontally outward from the base, toward the bottle) before closing.
        self.declare_parameter('center_forward_m', 0.06, dyn)
        # BOTTOM shelf only: go this much extra lower and forward before grabbing
        # (bottom bottles sit lower and further in than the standoff lands).
        # Per-arm: the left shelf needs lower + forward; the right just needs the
        # extra lower.
        self.declare_parameter('left_bottom_extra_lower_m', 0.03, dyn)
        self.declare_parameter('left_bottom_extra_forward_m', 0.02, dyn)
        self.declare_parameter('right_bottom_extra_lower_m', 0.02, dyn)
        self.declare_parameter('right_bottom_extra_forward_m', 0.0, dyn)
        # Centered grab: after closing on the bottle, raise shoulder_lift this
        # many degrees to clear the shelf before pour/toss. Done in JOINT space
        # (not a cartesian/IK pose move) — on this 5-DOF arm a straight-up pose
        # move from the deep grab pose either fails to plan or loops the arm all
        # the way around. Negative raises the EE on this rig.
        self.declare_parameter('center_lift_deg', -8.0, dyn)
        # Leveling the gripper parallel to the GROUND can't be done with a fixed
        # wrist_flex delta (the needed angle depends on the shoulder/elbow tilt).
        # Instead we measure the gripper's tool pitch from TF and drive wrist_flex
        # by it. This sign maps "tool pitched down" -> the wrist_flex direction
        # that raises it; flip to -1 if leveling goes the wrong way on the rig.
        self.declare_parameter('center_wrist_level_sign', 1.0, dyn)
        # --- Step-by-step testing ----------------------------------------- #
        # Stop the run after a given stage (useful for bringing up a new arm):
        #   'pose'   -> stop after reaching the standoff (go-to-pose only)
        #   'probe'  -> at the standoff, nudge shoulder_pan once and report the
        #               bbox shift (calibrates center_sign_pan), then stop
        #   'center' -> stop after Phase B visual-servo centering (+offset)
        #   'grab'   -> stop after the grab sequence (centered or open-loop),
        #               before pour/toss — i.e. any non-'full' value stops here
        #   'align'  -> stop after the shoulder_pan alignment
        #   'full'   -> run the entire grab + pour/toss (default)
        self.declare_parameter('stop_after', 'full')
        # When two arms share the one MoveIt move_group (e.g. the mixer arm runs
        # while the alcohol arm is still pouring), a plan can fail because the
        # other arm is momentarily in the way / the planner is busy. Retry failed
        # MOVES this many times, waiting plan_retry_delay s between tries, so the
        # arm slips in as soon as MoveIt finds a collision-free window. 0 = off
        # (single-arm default). The bartender turns this on for the mixer arm.
        self.declare_parameter('plan_retries', 0)
        self.declare_parameter('plan_retry_delay', 1.5, dyn)

        self._base_frame = (
            self.get_parameter('base_frame').get_parameter_value().string_value
        )
        # float(...) coerces values that ROS parsed as int (dynamic typing).
        self._offset = float(self.get_parameter('offset').value)
        self._z_offset = float(self.get_parameter('z_offset').value)
        self._right_pan_cw_deg = float(self.get_parameter('right_pan_cw_deg').value)
        self._left_pan_cw_deg = float(self.get_parameter('left_pan_cw_deg').value)
        self._pan_cw_deg = self._right_pan_cw_deg   # selected per-arm in run()
        self._wrist_up_deg = float(self.get_parameter('wrist_up_deg').value)
        self._approach_dist = float(self.get_parameter('approach_dist').value)
        self._retract_multiplier = float(
            self.get_parameter('retract_multiplier').value)
        self._retract_after_grab = (
            self.get_parameter('retract_after_grab').get_parameter_value().bool_value)
        self._shelf_z_threshold = float(
            self.get_parameter('shelf_z_threshold').value)
        self._bottom_shelf_drop = float(
            self.get_parameter('bottom_shelf_drop').value)
        self._gripper_open_pos = float(self.get_parameter('gripper_open_pos').value)
        self._gripper_close_pos = float(self.get_parameter('gripper_close_pos').value)
        self._csv_path = (
            self.get_parameter('csv_path').get_parameter_value().string_value)
        self._right_drop_pose_from_end = int(
            self.get_parameter('right_drop_pose_from_end').value)
        self._left_drop_pose_from_end = int(
            self.get_parameter('left_drop_pose_from_end').value)
        self._drop_pose_from_end = self._right_drop_pose_from_end  # per-arm in run()
        self._drop_gripper_pos = float(
            self.get_parameter('drop_gripper_pos').value)
        self._stop_after = (
            self.get_parameter('stop_after').get_parameter_value().string_value)
        self._plan_retries = int(self.get_parameter('plan_retries').value)
        self._plan_retry_delay = float(self.get_parameter('plan_retry_delay').value)
        # --- Phase B centering params --- #
        self._center_enable = (
            self.get_parameter('center_enable').get_parameter_value().bool_value)
        # Per-arm camera-dependent values; the active one is picked in run() once
        # the arm is known (auto_arm may override the arm param).
        self._right_center_topic = (
            self.get_parameter('right_center_topic')
            .get_parameter_value().string_value)
        self._left_center_topic = (
            self.get_parameter('left_center_topic')
            .get_parameter_value().string_value)
        self._center_topic = self._right_center_topic  # selected per-arm in run()
        _raw_classes = (
            self.get_parameter('center_class').get_parameter_value().string_value)
        self._center_classes = {
            c.strip() for c in _raw_classes.split(',') if c.strip()}
        self._center_min_score = float(self.get_parameter('center_min_score').value)
        self._center_target_x = float(self.get_parameter('center_target_x').value)
        self._center_target_y = float(self.get_parameter('center_target_y').value)
        self._center_tol_px = float(self.get_parameter('center_tol_px').value)
        self._center_gain_pan = float(self.get_parameter('center_gain_pan').value)
        self._right_center_sign_pan = float(
            self.get_parameter('right_center_sign_pan').value)
        self._left_center_sign_pan = float(
            self.get_parameter('left_center_sign_pan').value)
        self._center_sign_pan = self._right_center_sign_pan  # per-arm in run()
        self._center_gain_lift = float(self.get_parameter('center_gain_lift').value)
        self._center_sign_lift = float(self.get_parameter('center_sign_lift').value)
        self._center_use_lift = (
            self.get_parameter('center_use_lift').get_parameter_value().bool_value)
        self._center_max_step_deg = float(
            self.get_parameter('center_max_step_deg').value)
        self._center_max_total_deg = float(
            self.get_parameter('center_max_total_deg').value)
        self._center_max_iters = int(self.get_parameter('center_max_iters').value)
        self._center_probe_deg = float(self.get_parameter('center_probe_deg').value)
        self._right_center_lift_bias_deg = float(
            self.get_parameter('right_center_lift_bias_deg').value)
        self._left_center_lift_bias_deg = float(
            self.get_parameter('left_center_lift_bias_deg').value)
        self._center_lift_bias_deg = self._right_center_lift_bias_deg  # per-arm in run()
        self._right_pre_center_pan_deg = float(
            self.get_parameter('right_pre_center_pan_deg').value)
        self._left_pre_center_pan_deg = float(
            self.get_parameter('left_pre_center_pan_deg').value)
        self._pre_center_pan_deg = self._right_pre_center_pan_deg  # per-arm in run()
        self._right_post_center_pan_deg = float(
            self.get_parameter('right_post_center_pan_deg').value)
        self._left_post_center_pan_deg = float(
            self.get_parameter('left_post_center_pan_deg').value)
        self._post_center_pan_deg = self._right_post_center_pan_deg  # per-arm in run()
        self._center_lower_m = float(self.get_parameter('center_lower_m').value)
        self._center_forward_m = float(
            self.get_parameter('center_forward_m').value)
        self._center_lift_deg = float(self.get_parameter('center_lift_deg').value)
        self._left_bottom_extra_lower_m = float(
            self.get_parameter('left_bottom_extra_lower_m').value)
        self._left_bottom_extra_forward_m = float(
            self.get_parameter('left_bottom_extra_forward_m').value)
        self._right_bottom_extra_lower_m = float(
            self.get_parameter('right_bottom_extra_lower_m').value)
        self._right_bottom_extra_forward_m = float(
            self.get_parameter('right_bottom_extra_forward_m').value)
        self._center_wrist_level_sign = float(
            self.get_parameter('center_wrist_level_sign').value)
        self._arm = (
            self.get_parameter('arm').get_parameter_value().string_value
        )
        self._arm_base_frame = (
            self.get_parameter('arm_base_frame').get_parameter_value().string_value
        )
        self._auto_arm = (
            self.get_parameter('auto_arm').get_parameter_value().bool_value
        )

        self._pose_client = ActionClient(
            self, EstimateShooterPose, 'estimate_shooter_pose'
        )
        self._move_client = ActionClient(
            self, MoveToPose, 'move_to_pose'
        )
        self._joint_client = ActionClient(
            self, MoveToJointStates, 'move_to_joint_states'
        )
        self._gripper_client = ActionClient(
            self, Gripper, 'gripper_command'
        )

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # Latest /joint_states, used to read the current shoulder_pan angle
        # before applying the post-arrival rotation.
        self._latest_joint_state = None
        self._joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._on_joint_state, 10
        )

        # Progress events for the bartender orchestrator (e.g. so the mixer arm
        # can start once the alcohol arm is a couple pour poses in). Published as
        # '<arm>:<event>', e.g. 'right:pour:2', 'right:done'.
        self.declare_parameter('event_topic', '/bartender/event')
        self._event_pub = self.create_publisher(
            String,
            self.get_parameter('event_topic').get_parameter_value().string_value,
            10)

        # Phase B: latest wrist-YOLO detections. The subscription is created in
        # run() (via _subscribe_wrist_yolo), after the arm — and thus the per-arm
        # center_topic — is known. A normal open-loop run never subscribes.
        self._latest_detections = None
        self._detections_sub = None

    def _emit(self, event: str):
        arm = self._arm or 'single'
        self._event_pub.publish(String(data=f'{arm}:{event}'))

    def _subscribe_wrist_yolo(self):
        """Subscribe to the selected arm's wrist-YOLO topic, if centering/probing."""
        if not (self._center_enable or self._stop_after in ('center', 'probe')):
            return
        self.get_logger().info(
            f'Wrist YOLO centering on topic "{self._center_topic}"')
        self._detections_sub = self.create_subscription(
            DetectionArray, self._center_topic, self._on_detections, 10
        )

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

    def _with_retries(self, attempt_fn, label: str) -> bool:
        """Run attempt_fn(); on failure retry up to plan_retries times, waiting
        plan_retry_delay s between tries. Lets an arm slip in once MoveIt finds a
        collision-free window while the other arm is moving in shared space."""
        for attempt in range(self._plan_retries + 1):
            if attempt_fn():
                return True
            if attempt < self._plan_retries:
                self.get_logger().warn(
                    f'{label} failed; retry {attempt + 1}/{self._plan_retries} in '
                    f'{self._plan_retry_delay:.1f}s (waiting for a clear window)...')
                time.sleep(self._plan_retry_delay)
        return False

    def send_move_to_pose(self, target_pose: Pose, cartesian: bool = False) -> bool:
        return self._with_retries(
            lambda: self._send_move_to_pose_once(target_pose, cartesian),
            'MoveToPose')

    def _send_move_to_pose_once(self, target_pose: Pose,
                                cartesian: bool = False) -> bool:
        goal = MoveToPose.Goal()
        goal.target_pose = target_pose
        goal.frame_id = self._base_frame
        goal.arm = self._arm
        goal.cartesian = cartesian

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

    def _on_joint_state(self, msg: JointState):
        self._latest_joint_state = msg

    def _wait_for_joint_state(self, timeout_sec: float = 5.0):
        deadline = self.get_clock().now() + Duration(seconds=timeout_sec)
        while rclpy.ok() and self._latest_joint_state is None:
            if self.get_clock().now() > deadline:
                return None
            rclpy.spin_once(self, timeout_sec=0.1)
        return self._latest_joint_state

    # ---- Phase B: wrist-camera visual-servo centering -------------------- #

    def _on_detections(self, msg: DetectionArray):
        self._latest_detections = msg

    def _best_bottle(self, timeout_sec: float = 3.0):
        """Poll fresh wrist-YOLO frames and return the first qualifying bottle.

        Detection on the close-up wrist view is marginal, so individual frames
        often come back empty even when the bottle is there. Rather than give up
        on the first empty frame, this keeps reading new DetectionArrays for up
        to timeout_sec and returns as soon as one contains a `center_class`
        detection at/above `center_min_score`. Returns (cx, cy, score, w, h) in
        pixels, or None if nothing qualifying shows up within the window.
        """
        if self._detections_sub is None:
            self.get_logger().error(
                'Centering needs the wrist YOLO: no subscription to '
                f'"{self._center_topic}". Set center_enable:=true.')
            return None
        deadline = self.get_clock().now() + Duration(seconds=timeout_sec)
        saw_message = False
        while rclpy.ok() and self.get_clock().now() <= deadline:
            self._latest_detections = None
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._latest_detections is None:
                continue
            saw_message = True
            # Among acceptable-class detections above the score floor, pick the
            # CLOSEST bottle — proxied by the LARGEST bbox area. With several
            # bottles in view (this shelf + the one below), score alone can lock
            # onto the wrong one; the nearest bottle (the grab target) is biggest.
            best = None
            best_area = -1.0
            for d in self._latest_detections.detections:
                if d.class_name not in self._center_classes:
                    continue
                if d.score < self._center_min_score:
                    continue
                area = d.bbox.size.x * d.bbox.size.y
                if area > best_area:
                    best, best_area = d, area
            if best is not None:
                return (
                    best.bbox.center.position.x, best.bbox.center.position.y,
                    best.score, best.bbox.size.x, best.bbox.size.y,
                )
        # Timed out — distinguish "topic silent" from "topic up but no bottle".
        if not saw_message:
            self.get_logger().warn(
                f'No messages on "{self._center_topic}" within {timeout_sec:.1f}s'
                ' — is the wrist YOLO running on this arm?')
        else:
            self.get_logger().warn(
                f'Wrist YOLO is publishing but saw no {sorted(self._center_classes)} '
                f'>= {self._center_min_score:.2f} within {timeout_sec:.1f}s.')
        return None

    def center_on_bottle(self) -> bool:
        """Closed-loop center the wrist camera on the bottle bbox.

        Proportional control: drive shoulder_pan from the horizontal pixel error
        and (optionally) shoulder_lift from the vertical error, until both are
        within center_tol_px or center_max_iters is hit. Replaces the open-loop
        per-arm shoulder_pan nudge. Returns True once centered (or close enough).
        """
        tx, ty = self._center_target_x, self._center_target_y

        # Capture the arm pose ONCE and hold every non-pan joint fixed at it, so
        # centering rotates the base horizontally and nothing else. (Re-reading
        # /joint_states each iteration, as apply_joint_deltas does, would lock in
        # gravity sag in shoulder_lift and drift the arm downward — very visible
        # on the heavier-sagging left arm.)
        prefix = f'{self._arm}_' if self._arm in ('left', 'right') else ''
        arm_joints = soa_robot.joint_names(prefix)      # prefixed, ordered
        base_joints = soa_robot.joint_names('')         # unprefixed, same order
        js = self._wait_for_joint_state()
        if js is None:
            self.get_logger().error('Centering: no /joint_states received')
            return False
        name_to_pos = dict(zip(js.name, js.position))
        try:
            positions = [name_to_pos[n] for n in arm_joints]
        except KeyError as e:
            self.get_logger().error(f'Centering: joint {e} missing from /joint_states')
            return False
        pan_i = base_joints.index('shoulder_pan')
        lift_i = base_joints.index('shoulder_lift')
        pan_ref = positions[pan_i]            # cap total pan swing around this
        pan_cap = math.radians(self._center_max_total_deg)

        # Pre-compensate gravity sag: bias the held shoulder_lift up front so the
        # arm settles at the intended height instead of drooping below it.
        if abs(self._center_lift_bias_deg) > 1e-6:
            positions[lift_i] += math.radians(self._center_lift_bias_deg)
            self.get_logger().info(
                f'Centering: shoulder_lift sag bias {self._center_lift_bias_deg:+.1f}deg')

        saw_bottle = False
        for i in range(self._center_max_iters):
            found = self._best_bottle()
            if found is None:
                if saw_bottle:
                    # Lost it after centering — at close range the bottle fills
                    # or leaves the frame and detection drops. Centering has
                    # done its job; proceed to the grab with the current pose.
                    self.get_logger().warn(
                        f'Centering iter {i}: lost the bottle (likely too close '
                        'to detect) — proceeding with the current alignment.')
                    return True
                self.get_logger().error(
                    f'Centering iter {i}: never detected '
                    f'{sorted(self._center_classes)} — cannot servo.')
                return False
            saw_bottle = True
            cx, cy, score, w, h = found
            dx, dy = cx - tx, cy - ty
            self.get_logger().info(
                f'Centering iter {i}: bbox=({cx:.0f},{cy:.0f}) size=({w:.0f}x{h:.0f}) '
                f'score={score:.2f} err=({dx:+.0f},{dy:+.0f})px '
                f'tol={self._center_tol_px:.0f}')

            x_ok = abs(dx) <= self._center_tol_px
            y_ok = (not self._center_use_lift) or abs(dy) <= self._center_tol_px
            if x_ok and y_ok:
                self.get_logger().info(f'Centered after {i} iteration(s).')
                return True

            # Accumulate onto the held reference pose (non-pan joints stay put).
            if not x_ok:
                step = self._clamp_step(
                    self._center_sign_pan * self._center_gain_pan * dx)
                new_pan = positions[pan_i] + math.radians(step)
                # Cap total swing so it can't pan into neighboring bottles.
                clamped = max(pan_ref - pan_cap, min(pan_ref + pan_cap, new_pan))
                if clamped != new_pan:
                    self.get_logger().warn(
                        f'Centering iter {i}: hit total pan cap '
                        f'(±{self._center_max_total_deg:.0f}deg) — not swinging '
                        'further to avoid other bottles; grabbing from here.')
                    positions[pan_i] = clamped
                    if not self._send_joint_goal(
                            arm_joints, positions, f'Center iter {i} (capped)'):
                        return False
                    return True
                positions[pan_i] = new_pan
            if self._center_use_lift and not y_ok:
                step = self._clamp_step(
                    self._center_sign_lift * self._center_gain_lift * dy)
                positions[lift_i] += math.radians(step)
            if not self._send_joint_goal(arm_joints, positions, f'Center iter {i}'):
                return False

        self.get_logger().warn(
            f'Centering hit max_iters={self._center_max_iters} without '
            'converging; proceeding with the best alignment reached.')
        return True

    def _clamp_step(self, step_deg: float) -> float:
        lim = self._center_max_step_deg
        return max(-lim, min(lim, step_deg))

    def center_probe(self) -> bool:
        """Calibration helper: nudge shoulder_pan once and report the bbox shift.

        Prints which way (and how far per degree) the bbox center moves, so you
        can set center_sign_pan (and a sane center_gain_pan). Does not converge.
        """
        before = self._best_bottle()
        if before is None:
            self.get_logger().error('Probe: no bottle detected to start from.')
            return False
        if not self.apply_joint_deltas(
                {'shoulder_pan': self._center_probe_deg}, 'Probe shoulder_pan'):
            return False
        after = self._best_bottle()
        if after is None:
            self.get_logger().error('Probe: lost the bottle after the nudge.')
            return False
        ddx = after[0] - before[0]
        ddy = after[1] - before[1]
        px_per_deg = ddx / self._center_probe_deg if self._center_probe_deg else 0.0
        # To DRIVE dx->0, the pan delta is sign*gain*dx; for that to oppose the
        # error, sign must make (px_per_deg * sign) negative.
        suggested_sign = -1.0 if px_per_deg > 0 else 1.0
        suggested_gain = abs(1.0 / px_per_deg) if abs(px_per_deg) > 1e-6 else 0.03
        self.get_logger().info(
            f'PROBE: +{self._center_probe_deg:.1f}deg shoulder_pan moved bbox '
            f'cx by {ddx:+.0f}px (cy {ddy:+.0f}px) -> {px_per_deg:+.1f} px/deg.\n'
            f'  Set center_sign_pan:={suggested_sign:+.0f} '
            f'(gain ~{min(suggested_gain, 0.1):.3f} deg/px for ~1px/iter near '
            'target; raise for faster, lower if it overshoots).')
        return True

    def apply_joint_deltas(self, deltas_deg: dict, label: str) -> bool:
        """Move the arm by relative joint deltas (degrees), holding other joints.

        `deltas_deg` keys are UNPREFIXED joint names (e.g. 'shoulder_pan',
        'wrist_flex'); values are degrees added to the current angle. Reads the
        current /joint_states and commands move_to_joint_states with only the
        named joints changed.
        """
        if not deltas_deg or all(abs(d) < 1e-6 for d in deltas_deg.values()):
            self.get_logger().info(f'{label}: nothing to do (all deltas 0)')
            return True

        prefix = f'{self._arm}_' if self._arm in ('left', 'right') else ''
        arm_joints = soa_robot.joint_names(prefix)       # prefixed, ordered
        base_joints = soa_robot.joint_names('')          # unprefixed, same order
        idx = {name: i for i, name in enumerate(base_joints)}

        js = self._wait_for_joint_state()
        if js is None:
            self.get_logger().error(f'{label}: no /joint_states received')
            return False

        name_to_pos = dict(zip(js.name, js.position))
        try:
            positions = [name_to_pos[n] for n in arm_joints]
        except KeyError as e:
            self.get_logger().error(f'{label}: joint {e} missing from /joint_states')
            return False

        changes = []
        for jname, deg in deltas_deg.items():
            if jname not in idx:
                self.get_logger().error(f'{label}: unknown joint "{jname}"')
                return False
            i = idx[jname]
            before = positions[i]
            positions[i] = before + math.radians(deg)
            changes.append(
                f'{jname} {deg:+.1f}deg ({before:.3f}->{positions[i]:.3f} rad)'
            )
        self.get_logger().info(f'{label}: ' + ', '.join(changes))
        return self._send_joint_goal(arm_joints, positions, label)

    def _send_joint_goal(self, joint_names, positions, label: str) -> bool:
        return self._with_retries(
            lambda: self._send_joint_goal_once(joint_names, positions, label),
            label)

    def _send_joint_goal_once(self, joint_names, positions, label: str) -> bool:
        """Send absolute joint positions via move_to_joint_states; block for result."""
        goal = MoveToJointStates.Goal()
        goal.joint_names = joint_names
        goal.joint_positions = positions
        goal.arm = self._arm

        if not self._joint_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(
                f'{label}: move_to_joint_states_server unavailable — is it running?'
            )
            return False

        send_future = self._joint_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        gh = send_future.result()
        if not gh.accepted:
            self.get_logger().error(f'{label}: goal rejected')
            return False

        result_future = gh.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if result.success:
            self.get_logger().info(f'{label}: done')
        else:
            self.get_logger().error(f'{label}: failed — {result.message}')
        return result.success

    def set_gripper(self, position: float, label: str) -> bool:
        """Command the gripper to an absolute joint position (radians)."""
        goal = Gripper.Goal()
        goal.target_position = position
        goal.arm = self._arm
        self.get_logger().info(f'{label}: gripper -> {position:.4f} rad')

        if not self._gripper_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(
                f'{label}: gripper_server unavailable — is it running?'
            )
            return False

        send_future = self._gripper_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        gh = send_future.result()
        if not gh.accepted:
            self.get_logger().error(f'{label}: gripper goal rejected')
            return False

        result_future = gh.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if not result.success:
            self.get_logger().error(f'{label}: gripper failed — {result.message}')
        return result.success

    def _lookup_ee_pose(self):
        """Current end-effector pose in base_frame, via TF. None on failure."""
        prefix = f'{self._arm}_' if self._arm in ('left', 'right') else ''
        ee_frame = soa_robot.end_effector_name(prefix)   # e.g. 'gripper_link'
        try:
            tf = self._tf_buffer.lookup_transform(
                self._base_frame, ee_frame, Time(), timeout=Duration(seconds=2.0))
        except Exception as e:
            self.get_logger().error(
                f'Could not look up EE "{ee_frame}" in "{self._base_frame}": {e}')
            return None
        ps = PoseStamped()
        ps.header.frame_id = self._base_frame
        ps.pose.position.x = tf.transform.translation.x
        ps.pose.position.y = tf.transform.translation.y
        ps.pose.position.z = tf.transform.translation.z
        ps.pose.orientation = tf.transform.rotation
        return ps

    def _horizontal_approach_target(self, ee_pose: Pose, distance: float):
        """EE pose moved `distance` m horizontally outward from the base origin.

        Keeps Z and orientation fixed so the gripper goes straight in at the
        same height. Outward = the horizontal direction from the base origin to
        the current EE position (after the pan correction this points at the
        bottle).
        """
        x, y = ee_pose.position.x, ee_pose.position.y
        d = math.hypot(x, y)
        if d < 1e-6:
            self.get_logger().error(
                'EE is above the base origin; cannot derive approach direction')
            return None
        ux, uy = x / d, y / d
        target = Pose()
        target.position.x = x + distance * ux
        target.position.y = y + distance * uy
        target.position.z = ee_pose.position.z          # constant Z
        target.orientation = ee_pose.orientation        # hold orientation
        self.get_logger().info(
            f'Horizontal move {distance:+.3f} m (outward+) at constant '
            f'z={target.position.z:.3f} '
            f'({x:.3f},{y:.3f}) -> ({target.position.x:.3f},{target.position.y:.3f})'
        )
        return target

    def centered_grab_sequence(self, extra_lower_m: float = 0.0,
                               extra_forward_m: float = 0.0) -> bool:
        """Grab path used after Phase B visual-servo centering.

        Centering + the post-center offset have already lined the gripper up with
        the bottle. Steps:
          1. Lower center_lower_m straight down.
          2. Level the wrist parallel to the ground (after the descent — on this
             5-DOF arm the vertical move arcs the wrist down, so we level last).
          3. Open the gripper.
        (Go-in -> close -> hand-off to pour/toss come next.)
        """
        # 1. Lower straight down.
        lower_m = self._center_lower_m + extra_lower_m
        cur = self._lookup_ee_pose()
        if cur is None:
            return False
        down = Pose()
        down.position.x = cur.pose.position.x
        down.position.y = cur.pose.position.y
        down.position.z = cur.pose.position.z - lower_m
        down.orientation = cur.pose.orientation
        self.get_logger().info(
            f'Lower {lower_m:.3f} m '
            f'(z {cur.pose.position.z:.3f} -> {down.position.z:.3f})')
        if not self.send_move_to_pose(down, cartesian=True):
            self.get_logger().error('Centered lower move failed.')
            return False

        # 2. Level the wrist parallel to the ground (measured from TF).
        if not self.level_wrist_to_ground():
            return False

        # 3. Open the gripper.
        if not self.set_gripper(self._gripper_open_pos, 'Open gripper'):
            return False

        # 4. Move forward (horizontally outward toward the bottle), holding Z and
        #    orientation, so the open gripper goes around the bottle.
        forward_m = self._center_forward_m + extra_forward_m
        cur = self._lookup_ee_pose()
        if cur is None:
            return False
        fwd = self._gripper_forward_target(cur.pose, forward_m)
        if fwd is None:
            return False
        if not self.send_move_to_pose(fwd, cartesian=True):
            self.get_logger().error('Centered forward move failed.')
            return False

        # 5. Close the gripper on the bottle.
        if not self.set_gripper(self._gripper_close_pos, 'Close gripper'):
            return False

        # 6. Lift to clear the shelf before pour/toss — joint-space raise of
        #    shoulder_lift (robust; pose-based lifts fail/loop on this 5-DOF arm).
        if not self.apply_joint_deltas(
                {'shoulder_lift': self._center_lift_deg}, 'Lift to clear shelf'):
            return False
        return True

    @staticmethod
    def _quat_rotate(q, v):
        """Rotate vector v=(x,y,z) by geometry_msgs Quaternion q."""
        x, y, z, w = q.x, q.y, q.z, q.w
        vx, vy, vz = v
        tx = 2.0 * (y * vz - z * vy)
        ty = 2.0 * (z * vx - x * vz)
        tz = 2.0 * (x * vy - y * vx)
        return (vx + w * tx + (y * tz - z * ty),
                vy + w * ty + (z * tx - x * tz),
                vz + w * tz + (x * ty - y * tx))

    def _gripper_forward_target(self, ee_pose: Pose, distance: float):
        """EE pose moved `distance` m along the gripper's own horizontal pointing
        direction (tool axis = gripper -Z), holding Z and orientation.

        Unlike _horizontal_approach_target (which moves radially out from the base
        ORIGIN and so drifts sideways for an off-center arm), this goes straight
        the way the gripper faces — after centering+leveling that's straight at
        the bottle, so the approach doesn't slide laterally and tip it."""
        tx, ty, _ = self._quat_rotate(ee_pose.orientation, (0.0, 0.0, -1.0))
        h = math.hypot(tx, ty)
        if h < 1e-6:
            self.get_logger().error(
                'Gripper points vertically; cannot derive a forward direction.')
            return None
        ux, uy = tx / h, ty / h
        target = Pose()
        target.position.x = ee_pose.position.x + distance * ux
        target.position.y = ee_pose.position.y + distance * uy
        target.position.z = ee_pose.position.z
        target.orientation = ee_pose.orientation
        self.get_logger().info(
            f'Forward {distance:+.3f} m along gripper axis '
            f'({ee_pose.position.x:.3f},{ee_pose.position.y:.3f}) -> '
            f'({target.position.x:.3f},{target.position.y:.3f})')
        return target

    def level_wrist_to_ground(self) -> bool:
        """Drive wrist_flex so the gripper tool axis is horizontal (parallel to
        the ground), using the pitch measured from TF — independent of the
        shoulder/elbow angles. The tool axis is gripper_link -Z (points along
        base +X when level)."""
        ee = self._lookup_ee_pose()
        if ee is None:
            return False
        tx, ty, tz = self._quat_rotate(ee.pose.orientation, (0.0, 0.0, -1.0))
        # Pitch of the tool axis above horizontal (+ up, - down).
        pitch_deg = math.degrees(math.atan2(tz, math.hypot(tx, ty)))
        delta = self._center_wrist_level_sign * pitch_deg
        self.get_logger().info(
            f'Wrist parallel to ground: tool pitch {pitch_deg:+.1f}deg '
            f'-> wrist_flex {delta:+.1f}deg')
        if abs(delta) < 0.3:
            self.get_logger().info('Wrist already level (<0.3deg); skipping.')
            return True
        return self.apply_joint_deltas(
            {'wrist_flex': delta}, 'Wrist parallel to ground')

    def grab_sequence(self, bottom_shelf: bool = False,
                      skip_pan: bool = False) -> bool:
        """Post-arrival grab sequence.

        Top shelf:    pan -> level wrist -> open -> approach -> close -> retract.
        Bottom shelf: pan -> open -> approach -> lower -> level wrist -> close
                      -> retract  (goes down first, then fixes the wrist).

        skip_pan=True omits the open-loop shoulder_pan nudge — used when Phase B
        visual servoing has already lined the gripper up with the bottle.
        """
        # 1. Rotate shoulder_pan to line up with the bottle.
        #    pan_cw_deg is negated here to preserve the verified sign convention.
        if skip_pan:
            self.get_logger().info(
                'Skipping open-loop shoulder_pan (centered by Phase B).')
        elif not self.apply_joint_deltas(
                {'shoulder_pan': -self._pan_cw_deg}, 'Rotate shoulder_pan'):
            return False
        if self._stop_after == 'align':
            self.get_logger().info("stop_after='align': aligned to bottle, stopping.")
            return True

        # 2. Top shelf: level the wrist before approaching. Bottom shelf defers
        #    the wrist fix until after it has lowered (see step 4c).
        if not bottom_shelf:
            if not self.apply_joint_deltas(
                    {'wrist_flex': self._wrist_up_deg}, 'Level wrist'):
                return False

        # 3. Open the gripper.
        if not self.set_gripper(self._gripper_open_pos, 'Open gripper'):
            return False

        # 4. Go straight in horizontally (constant Z, orientation held).
        pre_grab = self._lookup_ee_pose()
        if pre_grab is None:
            return False
        approach_target = self._horizontal_approach_target(
            pre_grab.pose, self._approach_dist)
        if approach_target is None:
            return False
        if not self.send_move_to_pose(approach_target, cartesian=True):
            self.get_logger().error('Approach (move in) failed.')
            return False

        # 4b. Bottom shelf: lower straight down first, THEN fix the wrist.
        if bottom_shelf:
            cur = self._lookup_ee_pose()
            if cur is None:
                return False
            down = Pose()
            down.position.x = cur.pose.position.x
            down.position.y = cur.pose.position.y
            down.position.z = cur.pose.position.z - self._bottom_shelf_drop
            down.orientation = cur.pose.orientation   # keep current orientation
            self.get_logger().info(
                f'Bottom shelf: lowering {self._bottom_shelf_drop:.3f} m '
                f'(z {cur.pose.position.z:.3f} -> {down.position.z:.3f})'
            )
            if not self.send_move_to_pose(down, cartesian=True):
                self.get_logger().error('Bottom-shelf lower failed.')
                return False

            # 4c. Now level the wrist (deferred from step 2 for the bottom shelf).
            if not self.apply_joint_deltas(
                    {'wrist_flex': self._wrist_up_deg}, 'Level wrist'):
                return False

        # 5. Close the gripper fully on the bottle.
        if not self.set_gripper(self._gripper_close_pos, 'Close gripper'):
            return False

        # Phase C: skip the hardcoded pull-back and let pour/toss extract the
        # bottle (its first waypoint is a planned joint-space move).
        if not self._retract_after_grab:
            self.get_logger().info(
                'retract_after_grab=false: grabbed — going straight into '
                'pour/toss (no hardcoded pull-back).')
            return True

        # 6. Come back out along the same line by retract_multiplier x approach.
        grabbed = self._lookup_ee_pose()
        if grabbed is None:
            return False
        retract_dist = self._retract_multiplier * self._approach_dist
        retract_target = self._horizontal_approach_target(
            grabbed.pose, -retract_dist)   # negative = back away from the bottle
        if retract_target is None:
            return False
        self.get_logger().info(
            f'Retract: backing out {retract_dist:.3f} m '
            f'({self._retract_multiplier:.1f}x approach)'
        )
        return self.send_move_to_pose(retract_target, cartesian=True)

    def play_pour_and_toss(self) -> bool:
        """Drive through the pour/toss CSV, opening the gripper to drop the
        bottle at the configured pose (default: 3rd-to-last)."""
        prefix = f'{self._arm}_' if self._arm in ('left', 'right') else ''
        base_joints = soa_robot.joint_names('')        # CSV columns (unprefixed)
        goal_joints = soa_robot.joint_names(prefix)    # goal names (arm-prefixed)

        # Pick the trajectory file: explicit csv_path wins; otherwise the left
        # arm uses the left CSV and everything else uses the right CSV.
        path = self._csv_path or (
            '/home/ubuntu/techin517/pour_and_toss_left.csv'
            if self._arm == 'left'
            else '/home/ubuntu/techin517/pour_and_toss_right.csv'
        )

        try:
            with open(path) as f:
                rows = list(csv.DictReader(f))
        except OSError as e:
            self.get_logger().error(f'Could not read pour/toss CSV "{path}": {e}')
            return False
        if not rows:
            self.get_logger().error(f'Pour/toss CSV "{path}" is empty')
            return False

        n = len(rows)
        # 0-based index of the pose where the gripper opens. drop_pose_from_end=3
        # -> 3rd-to-last. <=0 disables the drop.
        drop_index = (n - self._drop_pose_from_end
                      if self._drop_pose_from_end > 0 else -1)
        self.get_logger().info(
            f'=== Pour & toss: {n} poses from {path}; '
            + (f'gripper opens at pose {drop_index + 1}/{n} ==='
               if 0 <= drop_index < n else 'no gripper drop ===')
        )

        self._emit('pouring')         # UI phase
        for i, row in enumerate(rows):
            try:
                positions = [float(row[j]) for j in base_joints]
            except (KeyError, ValueError) as e:
                self.get_logger().error(f'Pour/toss row {i + 1}: bad data ({e})')
                return False
            # Execution can miss MoveIt's goal tolerance mid-toss (the bottle's
            # weight makes the arm lag the fast trajectory). Retry once, then
            # keep going to the next pose rather than aborting the whole toss —
            # each pose is absolute, so the next one re-plans from wherever we are.
            ok = self._send_joint_goal(goal_joints, positions, f'pour/toss {i + 1}/{n}')
            if not ok:
                self.get_logger().warn(
                    f'Pour/toss pose {i + 1}/{n} failed; retrying once.')
                ok = self._send_joint_goal(
                    goal_joints, positions, f'pour/toss {i + 1}/{n} (retry)')
            if not ok:
                self.get_logger().warn(
                    f'Pour/toss pose {i + 1}/{n} still failed — continuing to next pose.')
            if i == drop_index:
                self._emit('tossing')     # UI phase
                self.get_logger().info('Drop pose reached — opening gripper to release bottle')
                if not self.set_gripper(self._drop_gripper_pos, 'Drop bottle (open gripper)'):
                    return False

        self.get_logger().info('=== Pour & toss complete ===')
        return True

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

        # Pick the arm from the drink when auto_arm is enabled (bimanual stack):
        # mixers -> left, alcohols -> right.
        if self._auto_arm:
            self._arm = 'left' if shooter_name in MIXERS else 'right'
            self.get_logger().info(
                f"auto_arm: '{shooter_name}' -> {self._arm} arm")

        # Apply per-arm tuned values (arms are identical; only these differ).
        is_left = (self._arm == 'left')
        self._pan_cw_deg = (
            self._left_pan_cw_deg if is_left else self._right_pan_cw_deg)
        self._drop_pose_from_end = (
            self._left_drop_pose_from_end if is_left
            else self._right_drop_pose_from_end)
        # Per-arm centering (camera-dependent): topic, pan sign, pre/post nudges.
        self._center_topic = (
            self._left_center_topic if is_left else self._right_center_topic)
        self._center_sign_pan = (
            self._left_center_sign_pan if is_left else self._right_center_sign_pan)
        self._pre_center_pan_deg = (
            self._left_pre_center_pan_deg if is_left
            else self._right_pre_center_pan_deg)
        self._post_center_pan_deg = (
            self._left_post_center_pan_deg if is_left
            else self._right_post_center_pan_deg)
        self._center_lift_bias_deg = (
            self._left_center_lift_bias_deg if is_left
            else self._right_center_lift_bias_deg)
        self.get_logger().info(
            f'Tuning ({"left" if is_left else "right"}): '
            f'pan_cw_deg={self._pan_cw_deg}, '
            f'drop_pose_from_end={self._drop_pose_from_end}, '
            f'center: topic={self._center_topic} sign={self._center_sign_pan:+.0f} '
            f'pre={self._pre_center_pan_deg:+.1f} post={self._post_center_pan_deg:+.1f}')

        # Now that the arm (and its wrist topic) is fixed, subscribe to its YOLO.
        self._subscribe_wrist_yolo()

        self._emit('seeing')          # UI phase: locate + approach + align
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

        if not self.send_move_to_pose(target_pose):
            return
        if self._stop_after == 'pose':
            self.get_logger().info("stop_after='pose': reached standoff, stopping.")
            return

        # Classify the shelf from the detected bottle height (top ~0.16,
        # bottom ~0.05). Used below to skip the post-center offset for the left
        # bottom shelf, and by the open-loop grab for the straight-down move.
        bottom_shelf = pose_in_base.position.z < self._shelf_z_threshold
        self.get_logger().info(
            f'Shelf: {"BOTTOM" if bottom_shelf else "TOP"} '
            f'(bottle z={pose_in_base.position.z:.3f}, '
            f'threshold={self._shelf_z_threshold:.3f})')

        # Phase B: at the standoff, optionally nudge shoulder_pan to bring the
        # bottle into the wrist camera's view (the overhead standoff can land too
        # far to one side to see it), then calibrate/visual-servo center.
        if (self._center_enable or self._stop_after in ('center', 'probe')) \
                and abs(self._pre_center_pan_deg) > 1e-6:
            if not self.apply_joint_deltas(
                    {'shoulder_pan': self._pre_center_pan_deg},
                    'Pre-center nudge (bottle into wrist view)'):
                return
        if self._stop_after == 'probe':
            self.center_probe()
            return
        if self._center_enable:
            if not self.center_on_bottle():
                self.get_logger().error('Centering failed; skipping grab.')
                return
            # Camera-gripper parallax offset: line the GRIPPER up with the bottle
            # now that the camera is centered. This is the final grab-start pose.
            if abs(self._post_center_pan_deg) > 1e-6:
                if not self.apply_joint_deltas(
                        {'shoulder_pan': self._post_center_pan_deg},
                        'Post-center gripper-align offset'):
                    return
            if self._stop_after == 'center':
                self.get_logger().info("stop_after='center': centered, stopping.")
                return

        # Arrived at the bottle: run the grab.
        self._emit('grabbing')        # UI phase
        if self._center_enable:
            # Phase B path: visual servoing already lined the gripper up, so use
            # the centered grab (straighten wrist -> lower -> open -> ...) rather
            # than the open-loop shelf grab. The left bottom shelf needs to go a
            # bit lower and further in.
            extra_lower = extra_forward = 0.0
            if bottom_shelf:
                if is_left:
                    extra_lower = self._left_bottom_extra_lower_m
                    extra_forward = self._left_bottom_extra_forward_m
                else:
                    extra_lower = self._right_bottom_extra_lower_m
                    extra_forward = self._right_bottom_extra_forward_m
                if abs(extra_lower) > 1e-6 or abs(extra_forward) > 1e-6:
                    self.get_logger().info(
                        f'{"Left" if is_left else "Right"} bottom shelf: '
                        f'+{extra_lower:.3f} m lower, +{extra_forward:.3f} m forward.')
            if not self.centered_grab_sequence(extra_lower, extra_forward):
                self.get_logger().error(
                    'Centered grab failed; skipping pour & toss.')
                return
        else:
            # Open-loop shelf grab. bottom_shelf (classified above) adds a
            # straight-down move before closing (see grab_sequence).
            # (pan -> level wrist -> open -> approach -> [lower if bottom] ->
            # close -> retract).
            if not self.grab_sequence(bottom_shelf):
                self.get_logger().error(
                    'Grab sequence failed; skipping pour & toss.')
                return

        if self._stop_after != 'full':
            self.get_logger().info(
                f"stop_after='{self._stop_after}': stopping before pour & toss.")
            return

        # Then run the pour & toss trajectory (drops the bottle near the end).
        self.play_pour_and_toss()
        self._emit('done')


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
