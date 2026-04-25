"""
Launch only the shooter pose estimator and the camera→robot static transform.

Assumes the following are already running in separate terminals:
  1. ros2 launch soa_bringup soa_bringup.launch.py cameras:=true
       → publishes follower/base_link TF tree + overhead RealSense camera
  2. ros2 launch yolo_bringup yolo.launch.py \\
         model:=... \\
         input_image_topic:=/static_camera/overhead_cam/color/image_raw \\
         input_depth_topic:=/static_camera/overhead_cam/aligned_depth_to_color/image_raw \\
         input_depth_info_topic:=/static_camera/overhead_cam/aligned_depth_to_color/camera_info \\
         use_3d:=True \\
         target_frame:=overhead_camoverhead_cam_color_optical_frame
       → publishes /yolo/detections_3d with bbox3d in camera frame
  3. ros2 launch soa_moveit_config soa_moveit_bringup.launch.py (MoveIt2 + move_to_pose_server)

Camera→robot TF
---------------
This launch publishes a static transform bridging the overhead camera TF tree to
the robot TF tree: follower/base_link → overhead_camoverhead_cam_color_optical_frame

The x/y/z (metres) and roll/pitch/yaw (radians) must be physically measured or
obtained from hand-eye calibration. They default to zeros as placeholders — the
3D positions in robot frame will be wrong until real values are provided.

Usage:
    ros2 launch shooter_pose_estimation shooter_pose_estimation.launch.py
    ros2 launch shooter_pose_estimation shooter_pose_estimation.launch.py \\
        cam_x:=0.3 cam_y:=0.0 cam_z:=0.8 cam_pitch:=1.5708
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Actual TF frame published by the overhead RealSense color stream.
# realsense2_camera concatenates tf_prefix ("overhead_cam") + camera_name ("overhead_cam")
# + stream suffix, giving this double-prefixed name.
CAMERA_FRAME = 'overhead_camoverhead_cam_color_optical_frame'

# Robot base frame published by soa_moveit_bringup robot_state_publisher (no namespace/prefix).
ROBOT_BASE_FRAME = 'base_link'

# Topic published by yolo_bringup detect_3d_node (namespace=yolo by default).
DETECTIONS_3D_TOPIC = '/yolo/detections_3d'


def generate_launch_description():

    # ----- Camera extrinsic: overhead_cam position in follower/base_link coords -----
    cam_x_arg     = DeclareLaunchArgument('cam_x',     default_value='0.0', description='Camera X from base_link (m)')
    cam_y_arg     = DeclareLaunchArgument('cam_y',     default_value='0.0', description='Camera Y from base_link (m)')
    cam_z_arg     = DeclareLaunchArgument('cam_z',     default_value='0.0', description='Camera Z from base_link (m)')
    cam_roll_arg  = DeclareLaunchArgument('cam_roll',  default_value='0.0', description='Camera roll  (rad)')
    cam_pitch_arg = DeclareLaunchArgument('cam_pitch', default_value='0.0', description='Camera pitch (rad)')
    cam_yaw_arg   = DeclareLaunchArgument('cam_yaw',   default_value='0.0', description='Camera yaw   (rad)')

    target_class_arg = DeclareLaunchArgument(
        'target_class',
        default_value='shooter',
        description='YOLO class name to track',
    )
    approach_offset_y_arg = DeclareLaunchArgument(
        'approach_offset_y',
        default_value='0.0127',
        description='Y standoff distance in metres (half inch = 0.0127 m)',
    )
    min_confidence_arg = DeclareLaunchArgument(
        'min_confidence',
        default_value='0.5',
        description='Minimum YOLO detection confidence',
    )

    cam_x     = LaunchConfiguration('cam_x')
    cam_y     = LaunchConfiguration('cam_y')
    cam_z     = LaunchConfiguration('cam_z')
    cam_roll  = LaunchConfiguration('cam_roll')
    cam_pitch = LaunchConfiguration('cam_pitch')
    cam_yaw   = LaunchConfiguration('cam_yaw')
    target_class      = LaunchConfiguration('target_class')
    approach_offset_y = LaunchConfiguration('approach_offset_y')
    min_confidence    = LaunchConfiguration('min_confidence')

    # ----- Static transform: follower/base_link → overhead_camoverhead_cam_color_optical_frame -----
    # Gives TF2 the path it needs to transform detections from camera frame to robot frame.
    # static_transform_publisher order: x y z yaw pitch roll parent child
    camera_to_base_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='overhead_cam_to_base_tf',
        arguments=[
            cam_x, cam_y, cam_z,
            cam_yaw, cam_pitch, cam_roll,
            ROBOT_BASE_FRAME,
            CAMERA_FRAME,
        ],
        output='screen',
    )

    # ----- Shooter pose estimator -----
    # Subscribes to /yolo/detections_3d (published by yolo_bringup),
    # transforms each detection to follower/base_link, applies Y approach offset,
    # and publishes the approach pose. Call ~/approach_shooter (std_srvs/Trigger)
    # to send the latest pose to the move_to_pose action server.
    pose_estimator_node = Node(
        package='shooter_pose_estimation',
        executable='pose_estimator',
        name='shooter_pose_estimator',
        parameters=[{
            'target_class':        target_class,
            'base_frame':          ROBOT_BASE_FRAME,
            'approach_offset_y':   approach_offset_y,
            'min_confidence':      min_confidence,
            'detections_topic':    DETECTIONS_3D_TOPIC,
            'move_to_pose_action': 'move_to_pose',
        }],
        output='screen',
    )

    return LaunchDescription([
        cam_x_arg, cam_y_arg, cam_z_arg,
        cam_roll_arg, cam_pitch_arg, cam_yaw_arg,
        target_class_arg,
        approach_offset_y_arg,
        min_confidence_arg,
        camera_to_base_tf,
        pose_estimator_node,
    ])
