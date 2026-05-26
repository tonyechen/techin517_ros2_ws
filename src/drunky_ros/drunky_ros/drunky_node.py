#!/usr/bin/env python3
"""
Drunky orchestrator — serve a drink end to end.

Given a bottle name, runs the test sequence:
  1. estimate_shooter_pose  — locate the bottle (YOLO 3D -> pose).
  2. move_to_pose           — drive the arm to a standoff pose in front of it
                              (radial offset toward the arm base, wrist
                              parallel to the ground).
  3. gripper_command        — open the gripper.
  4. switch_controller      — hand the arm from MoveIt (JTC) to the Rosetta
                              forward command controller.
  5. run_policy             — execute the grab_and_pour ACT policy.

This is the first, deliberately simple, version of a flow that will grow. The
node is launched alongside the stack and waits for a trigger; it does not run
on its own. Trigger it by publishing the bottle name:

    ros2 topic pub /drunky/order std_msgs/msg/String "{data: gin}" --once

Or set the `shooter_name` parameter to auto-run one order shortly after start.

The pose math (radial offset + yaw orientation) is intentionally duplicated
from soa_apps/go_to_drink.py to keep this orchestrator self-contained.
"""

import math
import threading

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time

import tf2_ros
import tf2_geometry_msgs  # noqa: F401 – registers PoseStamped transform support

from geometry_msgs.msg import Pose, PoseStamped
from std_msgs.msg import String

from soa_interfaces.action import EstimateShooterPose, Gripper, MoveToPose
from soa_interfaces.srv import SwitchController
from rosetta_interfaces.action import RunPolicy


SUPPORTED_SHOOTERS = {
    'coke', 'gin', 'ginger_beer', 'orange_juice',
    'tequila', 'tonic_water', 'vodka', 'whiskey',
}

# Base (yaw=0) gripper orientation in base_link, wrist parallel to the ground.
# Same convention as soa_apps/go_to_drink.py: tool axis along +X, jaw axis
# vertical. The goal orientation is this yawed about base +Z to face the bottle.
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


class Drunky(Node):

    def __init__(self):
        super().__init__('drunky')

        # --- Parameters ---
        self.declare_parameter('shooter_name', '')      # auto-run if non-empty
        self.declare_parameter('arm', 'right')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('arm_base_frame', '')     # '' -> {arm}_base_link
        self.declare_parameter('offset', 0.11)           # radial standoff (m)
        self.declare_parameter('z_offset', -0.05)
        # Partial open (~1/4 of full open 1.7453); full open over-extends here.
        self.declare_parameter('gripper_open', 0.436)
        self.declare_parameter('policy_prompt', 'grab and pour')
        self.declare_parameter('estimate_action', 'estimate_shooter_pose')
        self.declare_parameter('move_action', 'move_to_pose')
        self.declare_parameter('gripper_action', 'gripper_command')
        self.declare_parameter('run_policy_action', 'run_policy')
        self.declare_parameter('switch_service', '/controller_switcher/switch_controller')
        self.declare_parameter('step_timeout', 120.0)    # per-step result timeout (s)

        g = self.get_parameter
        self._arm = g('arm').get_parameter_value().string_value
        self._base_frame = g('base_frame').get_parameter_value().string_value
        self._arm_base_frame = g('arm_base_frame').get_parameter_value().string_value
        self._offset = g('offset').get_parameter_value().double_value
        self._z_offset = g('z_offset').get_parameter_value().double_value
        self._gripper_open = g('gripper_open').get_parameter_value().double_value
        self._policy_prompt = g('policy_prompt').get_parameter_value().string_value
        self._timeout = g('step_timeout').get_parameter_value().double_value

        self._cb = ReentrantCallbackGroup()

        # --- Clients ---
        self._estimate = ActionClient(
            self, EstimateShooterPose,
            g('estimate_action').get_parameter_value().string_value,
            callback_group=self._cb)
        self._move = ActionClient(
            self, MoveToPose,
            g('move_action').get_parameter_value().string_value,
            callback_group=self._cb)
        self._gripper = ActionClient(
            self, Gripper,
            g('gripper_action').get_parameter_value().string_value,
            callback_group=self._cb)
        self._run_policy = ActionClient(
            self, RunPolicy,
            g('run_policy_action').get_parameter_value().string_value,
            callback_group=self._cb)
        self._switch = self.create_client(
            SwitchController,
            g('switch_service').get_parameter_value().string_value,
            callback_group=self._cb)

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # --- Trigger ---
        self._busy = threading.Lock()
        self._order_sub = self.create_subscription(
            String, '~/order', self._on_order, 10, callback_group=self._cb)

        # Optional auto-run: fire one order shortly after start (gives the
        # executor time to spin up) if shooter_name was provided.
        auto = g('shooter_name').get_parameter_value().string_value
        if auto:
            self._auto_name = auto
            self._auto_timer = self.create_timer(
                3.0, self._auto_fire, callback_group=self._cb)

        self.get_logger().info(
            f"Drunky ready (arm='{self._arm}'). "
            "Publish a bottle name to ~/order to serve a drink."
        )

    # ------------------------------------------------------------------ #
    # Trigger handling
    # ------------------------------------------------------------------ #
    def _auto_fire(self):
        self._auto_timer.cancel()
        self._start_order(self._auto_name)

    def _on_order(self, msg: String):
        self._start_order(msg.data.strip())

    def _start_order(self, bottle_name: str):
        if not self._busy.acquire(blocking=False):
            self.get_logger().warn('Already serving a drink; ignoring new order.')
            return
        threading.Thread(
            target=self._serve_wrapper, args=(bottle_name,), daemon=True
        ).start()

    def _serve_wrapper(self, bottle_name: str):
        try:
            self.serve(bottle_name)
        except Exception:
            self.get_logger().error(f'Order failed:\n{__import__("traceback").format_exc()}')
        finally:
            self._busy.release()

    # ------------------------------------------------------------------ #
    # Async helpers (work under a spinning MultiThreadedExecutor)
    # ------------------------------------------------------------------ #
    def _await(self, future, what: str) -> bool:
        """Block the worker thread until `future` completes (executor spins it)."""
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(timeout=self._timeout):
            self.get_logger().error(f'Timed out waiting for {what}')
            return False
        return True

    def _send_goal(self, client, goal, what: str, feedback_cb=None):
        """Send an action goal and block for the result. Returns result or None."""
        if not client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(f'{what}: action server unavailable')
            return None
        send_future = client.send_goal_async(goal, feedback_callback=feedback_cb)
        if not self._await(send_future, f'{what} (goal ack)'):
            return None
        gh = send_future.result()
        if gh is None or not gh.accepted:
            self.get_logger().error(f'{what}: goal rejected')
            return None
        result_future = gh.get_result_async()
        if not self._await(result_future, f'{what} (result)'):
            return None
        return result_future.result().result

    # ------------------------------------------------------------------ #
    # Pose math (duplicated from go_to_drink, kept minimal)
    # ------------------------------------------------------------------ #
    def _target_arm_base_frame(self) -> str:
        if self._arm_base_frame:
            return self._arm_base_frame
        if self._arm in ('left', 'right'):
            return f'{self._arm}_base_link'
        return self._base_frame

    def _arm_base_xy(self):
        """XY of the target arm's base-link origin, in base_frame. (0,0) on fail."""
        arm_frame = self._target_arm_base_frame()
        if arm_frame == self._base_frame:
            return 0.0, 0.0
        try:
            tf = self._tf_buffer.lookup_transform(
                self._base_frame, arm_frame, Time(), timeout=Duration(seconds=2.0))
            return tf.transform.translation.x, tf.transform.translation.y
        except Exception as e:
            self.get_logger().warn(
                f'Could not look up "{arm_frame}" in "{self._base_frame}": {e}. '
                'Using base_frame origin for the radial offset.')
            return 0.0, 0.0

    def _horizontal_orientation(self, yaw: float):
        s, c = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        return quat_mul((0.0, 0.0, s, c), GRASP_ORIENTATION)

    def _to_base_frame(self, pose, frame_id: str):
        """Transform a pose from frame_id into base_frame via TF."""
        if not frame_id or frame_id == self._base_frame:
            return pose
        ps = PoseStamped()
        ps.header.frame_id = frame_id
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose = pose
        try:
            return self._tf_buffer.transform(
                ps, self._base_frame, timeout=Duration(seconds=2.0)).pose
        except Exception as e:
            self.get_logger().error(
                f'TF "{frame_id}" -> "{self._base_frame}" failed: {e}')
            return None

    def _build_target_pose(self, pose_in_base: Pose) -> Pose:
        bx, by = pose_in_base.position.x, pose_in_base.position.y
        ax, ay = self._arm_base_xy()
        vx, vy = ax - bx, ay - by                      # bottle -> arm base
        d = (vx * vx + vy * vy) ** 0.5
        if d > 1e-6:
            tx = bx + self._offset * vx / d
            ty = by + self._offset * vy / d
            yaw = math.atan2(-vy, -vx)                  # arm base -> bottle
        else:
            tx, ty, yaw = bx, by, 0.0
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

    # ------------------------------------------------------------------ #
    # The sequence
    # ------------------------------------------------------------------ #
    def serve(self, bottle_name: str):
        if bottle_name not in SUPPORTED_SHOOTERS:
            self.get_logger().error(
                f'Unknown bottle "{bottle_name}". Valid: {sorted(SUPPORTED_SHOOTERS)}')
            return
        self.get_logger().info(f'=== Serving "{bottle_name}" with the {self._arm} arm ===')

        # 1) Locate the bottle.
        eg = EstimateShooterPose.Goal()
        eg.shooter_name = bottle_name
        est = self._send_goal(self._estimate, eg, 'estimate_shooter_pose')
        if est is None or not est.success:
            self.get_logger().error('Step 1 (pose estimate) failed. Aborting.')
            return
        self.get_logger().info(
            f'Bottle at ({est.pose.position.x:.3f}, {est.pose.position.y:.3f}, '
            f'{est.pose.position.z:.3f}) in "{est.frame_id}"')

        # 2) Go to the drink.
        pose_in_base = self._to_base_frame(est.pose, est.frame_id)
        if pose_in_base is None:
            return
        mg = MoveToPose.Goal()
        mg.target_pose = self._build_target_pose(pose_in_base)
        mg.frame_id = self._base_frame
        mg.arm = self._arm
        move = self._send_goal(self._move, mg, 'move_to_pose')
        if move is None or not move.success:
            self.get_logger().error('Step 2 (move_to_pose) failed. Aborting.')
            return

        # 3) Open the gripper.
        gg = Gripper.Goal()
        gg.target_position = self._gripper_open
        gg.arm = self._arm
        grip = self._send_goal(self._gripper, gg, 'gripper_command')
        if grip is None or not grip.success:
            self.get_logger().error('Step 3 (open gripper) failed. Aborting.')
            return

        # 4) Hand the arm to Rosetta (JTC -> forward command controller).
        if not self._switch_to_forward():
            self.get_logger().error('Step 4 (controller switch) failed. Aborting.')
            return

        # 5) Run the grab_and_pour policy.
        rg = RunPolicy.Goal()
        rg.prompt = self._policy_prompt
        run = self._send_goal(
            self._run_policy, rg, 'run_policy', feedback_cb=self._policy_feedback)
        if run is None or not run.success:
            self.get_logger().error('Step 5 (run_policy) failed.')
            return

        self.get_logger().info(f'=== Done serving "{bottle_name}" ===')

    def _switch_to_forward(self) -> bool:
        if not self._switch.wait_for_service(timeout_sec=10.0):
            self.get_logger().error('switch_controller service unavailable')
            return False
        req = SwitchController.Request()
        req.controller_type = 'forward'
        future = self._switch.call_async(req)
        if not self._await(future, 'switch_controller'):
            return False
        res = future.result()
        if res is None or not res.success:
            self.get_logger().error('switch_controller reported failure')
            return False
        self.get_logger().info(f'Controllers now: {res.current_controller}')
        return True

    def _policy_feedback(self, fb):
        f = fb.feedback
        self.get_logger().info(
            f'policy: {f.status} published={f.published_actions} queue={f.queue_depth}')


def main(args=None):
    rclpy.init(args=args)
    node = Drunky()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
