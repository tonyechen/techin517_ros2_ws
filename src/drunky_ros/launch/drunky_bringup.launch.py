"""Full-stack bringup for the Drunky grab-and-pour test (right arm, bimanual).

Brings up, in one launch (mirrors launch_commands.md):
  - bi_soa_moveit_bringup     : MoveIt + ros2_control + RSP + JTC controllers
  - right_*_fwd_controller    : forward command controllers, spawned INACTIVE
                                (bi_soa_moveit_bringup only spawns the JTC set;
                                 these must exist for the switch-to-Rosetta step)
  - static TF                 : overhead camera -> right_base_link (hand-eye)
  - YOLO 2D detection         : on the overhead RGB image
  - bottle_depth_node         : nearest-depth 3D -> /yolo/detections_3d in base_link
  - move_to_pose_server       : MoveIt IK/plan/execute action
  - pose_estimation_server    : estimate_shooter_pose action
  - gripper_server            : gripper_command action
  - controller_switcher       : arm=right, starts in 'jtc' (MoveIt active)
  - rosetta_client            : grab_and_pour ACT policy (bimanual contract)
  - drunky                    : the orchestrator (waits for ~/order)

Trigger a run after everything is up:
    ros2 topic pub /drunky/order std_msgs/msg/String "{data: gin}" --once
or set shooter_name:=<bottle> to auto-run one order on start.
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
    pretrained = LaunchConfiguration('pretrained_name_or_path')
    shooter_name = LaunchConfiguration('shooter_name')

    drunky_share = get_package_share_directory('drunky_ros')
    moveit_share = get_package_share_directory('bi_soa_moveit_config')
    yolo_share = get_package_share_directory('yolo_bringup')
    rosetta_share = get_package_share_directory('rosetta')

    contract = os.path.join(
        drunky_share, 'contracts', 'so_101_grab_and_pour_bimanual.yaml')

    args = [
        DeclareLaunchArgument(
            'model',
            default_value='/home/ubuntu/techin517/alcohol_detection_model/run/weights/best.pt',
            description='YOLO .pt model for bottle detection.'),
        DeclareLaunchArgument(
            'input_image_topic',
            default_value='/static_camera/overhead_cam/color/image_raw',
            description='Overhead RGB topic for YOLO 2D detection.'),
        DeclareLaunchArgument(
            'input_depth_topic',
            default_value='/static_camera/overhead_cam/aligned_depth_to_color/image_raw',
            description='Aligned depth image for bottle_depth_node.'),
        DeclareLaunchArgument(
            'input_depth_info_topic',
            default_value='/static_camera/overhead_cam/aligned_depth_to_color/camera_info',
            description='Aligned depth camera_info for bottle_depth_node.'),
        DeclareLaunchArgument(
            'pretrained_name_or_path',
            default_value='/home/ubuntu/techin517/outputs/train/grab_and_pour_right_v5/checkpoints/last/pretrained_model',
            description='LeRobot ACT policy checkpoint for grab_and_pour.'),
        DeclareLaunchArgument(
            'shooter_name',
            default_value='',
            description='If set, drunky auto-runs one order on start; else waits for ~/order.'),
    ]

    # --- MoveIt + ros2_control + RSP + JTC controllers (global namespace) ---
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(moveit_share, 'launch', 'bi_soa_moveit_bringup.launch.py')),
    )

    # --- Forward command controllers, loaded INACTIVE so the switch can
    #     activate them later. Their type+params are declared at startup in
    #     bi_soa_moveit_config/config/moveit_controllers_hw.yaml, so a bare
    #     spawner loads them (same pattern as the JTC controllers). ---
    fwd_spawners = [
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=[name, '--inactive',
                       '--controller-manager', '/controller_manager',
                       '--controller-manager-timeout', '60'],
            output='screen',
        )
        for name in ('right_arm_fwd_controller', 'right_gripper_fwd_controller')
    ]

    # --- Hand-eye static TF: overhead camera in the RIGHT arm's base frame.
    #     Values were calibrated against the right arm's base (which is
    #     right_base_link in the bimanual URDF), so publish there, not base_link. ---
    camera_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='overhead_cam_calibration_tf',
        arguments=[
            '--x', '0.044184', '--y', '0.168245', '--z', '0.332111',
            '--qx', '-0.004642', '--qy', '0.363628',
            '--qz', '0.009791', '--qw', '0.931481',
            '--frame-id', 'right_base_link',
            '--child-frame-id', 'overhead_camoverhead_cam_overhead_cam_link',
        ],
        output='screen',
    )

    # --- YOLO 2D detection (bottle_depth does the 3D step) ---
    yolo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(yolo_share, 'launch', 'yolo.launch.py')),
        launch_arguments={
            'model': model,
            'input_image_topic': image_topic,
        }.items(),
    )

    bottle_depth = Node(
        package='bottle_depth',
        executable='bottle_depth_node',
        name='bottle_depth_node',
        output='screen',
        parameters=[{'target_frame': 'base_link'}],
        remappings=[
            ('detections', '/yolo/detections'),
            ('depth_image', depth_topic),
            ('depth_info', depth_info_topic),
            ('detections_3d', '/yolo/detections_3d'),
        ],
    )

    # --- SOA action servers ---
    move_to_pose = Node(
        package='soa_functions', executable='move_to_pose_server',
        name='move_to_pose_server', output='screen')
    pose_estimation = Node(
        package='soa_functions', executable='pose_estimation_server',
        name='pose_estimation_server', output='screen')
    gripper = Node(
        package='soa_functions', executable='gripper_server',
        name='gripper_server', output='screen')

    # --- Controller switcher for the right arm; MoveIt (jtc) is active first ---
    controller_switcher = Node(
        package='soa_functions', executable='controller_switcher',
        name='controller_switcher', output='screen',
        parameters=[{'arm': 'right', 'initial_mode': 'jtc'}])

    # --- Rosetta policy client (grab_and_pour, bimanual contract) ---
    rosetta = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(rosetta_share, 'launch', 'rosetta_client_launch.py')),
        launch_arguments={
            'contract_path': contract,
            'pretrained_name_or_path': pretrained,
        }.items(),
    )

    # --- The orchestrator ---
    drunky = Node(
        package='drunky_ros', executable='drunky_node',
        name='drunky', output='screen',
        parameters=[{'arm': 'right', 'shooter_name': shooter_name}])

    return LaunchDescription(
        args
        + [moveit]
        + fwd_spawners
        + [camera_tf, yolo, bottle_depth,
           move_to_pose, pose_estimation, gripper,
           controller_switcher, rosetta, drunky]
    )
