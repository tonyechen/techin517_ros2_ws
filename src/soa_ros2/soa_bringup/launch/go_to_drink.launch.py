"""Go to Drink full-pipeline bringup.

Starts everything needed for the `go_to_drink` app:
  - MoveIt + ros2_control + RSP + static base_link TF (soa_moveit_bringup)
  - Overhead camera -> base_link static TF (hand-eye calibration)
  - YOLO 2D detection on the overhead camera
  - bottle_depth_node (samples nearest depth pixels per bbox, publishes 3D)
  - move_to_pose_server action server
  - pose_estimation_server action server

After this launch is up, trigger the pipeline with:
    ros2 run soa_apps go_to_drink --ros-args -p shooter_name:=gin

Frames in this launch are the soa_moveit_bringup variant (no `follower/`
prefix). For the namespaced soa_bringup version, override `base_frame` on
the bottle_depth_node and on go_to_drink.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    model = LaunchConfiguration('model')
    image_topic = LaunchConfiguration('input_image_topic')
    depth_topic = LaunchConfiguration('input_depth_topic')
    depth_info_topic = LaunchConfiguration('input_depth_info_topic')
    base_frame = LaunchConfiguration('base_frame')

    moveit_share = get_package_share_directory('soa_moveit_config')
    yolo_share = get_package_share_directory('yolo_bringup')

    moveit_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(moveit_share, 'launch', 'soa_moveit_bringup.launch.py')
        ),
    )

    # Hand-eye calibration: overhead Realsense pose in base_link.
    # Publish to the camera URDF root (cam_link) — the Realsense driver
    # owns the cam_link -> color_frame -> color_optical_frame chain.
    overhead_cam_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='overhead_cam_calibration_tf',
        arguments=[
            '--x', '0.044184', '--y', '0.168245', '--z', '0.332111',
            '--qx', '-0.004642', '--qy', '0.363628',
            '--qz', '0.009791', '--qw', '0.931481',
            '--frame-id', 'base_link',
            '--child-frame-id', 'overhead_camoverhead_cam_overhead_cam_link',
        ],
        output='screen',
    )

    yolo_detection = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(yolo_share, 'launch', 'yolo.launch.py')
        ),
        launch_arguments={
            'model': model,
            'input_image_topic': image_topic,
        }.items(),
    )

    bottle_depth_node = Node(
        package='bottle_depth',
        executable='bottle_depth_node',
        name='bottle_depth_node',
        output='screen',
        parameters=[{'target_frame': base_frame}],
        remappings=[
            ('detections', '/yolo/detections'),
            ('depth_image', depth_topic),
            ('depth_info', depth_info_topic),
            ('detections_3d', '/yolo/detections_3d'),
        ],
    )

    move_to_pose_server = Node(
        package='soa_functions',
        executable='move_to_pose_server',
        name='move_to_pose_server',
        output='screen',
    )

    move_to_joint_states_server = Node(
        package='soa_functions',
        executable='move_to_joint_states_server',
        name='move_to_joint_states_server',
        output='screen',
    )

    gripper_server = Node(
        package='soa_functions',
        executable='gripper_server',
        name='gripper_server',
        output='screen',
    )

    pose_estimation_server = Node(
        package='soa_functions',
        executable='pose_estimation_server',
        name='pose_estimation_server',
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'model',
            default_value='/home/ubuntu/techin517/alcohol_detection_model/run/weights/best.pt',
            description='Path to the YOLO .pt model.',
        ),
        DeclareLaunchArgument(
            'input_image_topic',
            default_value='/static_camera/overhead_cam/color/image_raw',
            description='RGB image topic feeding YOLO 2D detection.',
        ),
        DeclareLaunchArgument(
            'input_depth_topic',
            default_value='/static_camera/overhead_cam/aligned_depth_to_color/image_raw',
            description='Aligned depth image topic for bottle_depth_node.',
        ),
        DeclareLaunchArgument(
            'input_depth_info_topic',
            default_value='/static_camera/overhead_cam/aligned_depth_to_color/camera_info',
            description='Aligned depth camera_info topic for bottle_depth_node.',
        ),
        DeclareLaunchArgument(
            'base_frame',
            default_value='base_link',
            description='TF frame the bottle pose is reported in. Use '
                        'follower/base_link with the soa_bringup variant.',
        ),
        moveit_bringup,
        overhead_cam_tf,
        yolo_detection,
        bottle_depth_node,
        move_to_pose_server,
        move_to_joint_states_server,
        gripper_server,
        pose_estimation_server,
    ])
