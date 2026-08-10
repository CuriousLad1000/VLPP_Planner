# Copyright (c) 2024 Franka Robotics GmbH
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import xacro
import xml.dom.minidom

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit, OnShutdown

from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch import LaunchContext, LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def load_controller(context: LaunchContext, controller_name):
    controller_name_str = context.perform_substitution(controller_name)
    return [Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster',
            controller_name_str,
            '--controller-manager-timeout', '30',
            # Added to route Gazebo's states over to MoveIt :
            '--controller-ros-args', '-r joint_states:=/franka/joint_states'
        ],
        parameters=[PathJoinSubstitution([
            FindPackageShare('franka_gazebo_bringup'),
            'config',
            'franka_gazebo_controllers.yaml'
        ])],
        output='screen',
    )]


def get_robot_description(context: LaunchContext, robot_type, load_gripper, franka_hand):
    robot_type_str = context.perform_substitution(robot_type)
    load_gripper_str = context.perform_substitution(load_gripper)
    franka_hand_str = context.perform_substitution(franka_hand)

    franka_xacro_file = os.path.join(
        get_package_share_directory('franka_gazebo_bringup'),
        'urdf',
        'franka_arm_cam.gazebo.xacro'  #'franka_arm.gazebo.xacro'  changed to franka_arm_cam.gazebo.xacro to add camera
    )

    robot_description_config = xacro.process_file(
        franka_xacro_file,
        mappings={
            'robot_type': robot_type_str,
            'hand': load_gripper_str,
            'ros2_control': 'true',
            'gazebo': 'true',
            'ee_id': franka_hand_str,
            'gazebo_effort': 'true'
        }
    )

    if not isinstance(robot_description_config, xml.dom.minidom.Document):
        raise RuntimeError(
            f'The given xacro file {franka_xacro_file} is not a valid xml format.')

    robot_description = {'robot_description': robot_description_config.toxml()}

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='both',
        parameters=[
            robot_description,
            #Added use sim time to sync
            {'use_sim_time': True}
        ],
        # Remapped joint_states topic to match moveit file.
        remappings=[
            ('/joint_states', '/franka/joint_states')
        ]
    )

    return [robot_state_publisher]


def generate_launch_description():
    # Configure ROS nodes for launch
    load_gripper_name = 'load_gripper'
    franka_hand_name = 'franka_hand'
    robot_type_name = 'robot_type'
    namespace_name = 'namespace'
    controller_name = 'controller'
    gz_args_name = 'gz_args'

    load_gripper = LaunchConfiguration(load_gripper_name)
    franka_hand = LaunchConfiguration(franka_hand_name)
    robot_type = LaunchConfiguration(robot_type_name)
    namespace = LaunchConfiguration(namespace_name)
    controller = LaunchConfiguration(controller_name)
    gz_args = LaunchConfiguration(gz_args_name)

    load_gripper_launch_argument = DeclareLaunchArgument(
        load_gripper_name,
        default_value='false',
        description='true/false for activating the gripper')
    franka_hand_launch_argument = DeclareLaunchArgument(
        franka_hand_name,
        default_value='franka_hand',
        description='Default value: franka_hand')
    robot_type_launch_argument = DeclareLaunchArgument(
        robot_type_name,
        default_value='fr3',
        description='Available values: fr3, fp3 and fer')
    namespace_launch_argument = DeclareLaunchArgument(
        namespace_name,
        default_value='',
        description='Namespace for the robot. If not set, the robot will be launched in the root namespace.')
    controller_launch_argument = DeclareLaunchArgument(
        controller_name,
        default_value='gravity_compensation_example_controller',
        description='The controller name to be used. You can choose one from the franka_example_controllers.')
    '''    
    gz_args_launch_argument = DeclareLaunchArgument(
        gz_args_name,
        default_value='-r empty.sdf',
        description='Extra args to be forwared to gazebo')
    '''
    # Update this path if your workspace is located somewhere else
    gz_args_launch_argument = DeclareLaunchArgument(
        gz_args_name,
        default_value=f'-r /home/ubuntu/vision_language_path_planner/3D_models/gz_world_sdf/no_shadow_empty.sdf',
        description='Extra args to be forwared to gazebo')
    
    # Get robot description
    robot_state_publisher = OpaqueFunction(
        function=get_robot_description,
        args=[robot_type, load_gripper, franka_hand])

    # Gazebo Sim Environment Setup
    franka_desc_dir = os.path.dirname(get_package_share_directory('franka_description'))
    
    try:
        # Dynamically fetch your separate RealSense workspace directory
        realsense_desc_dir = os.path.dirname(get_package_share_directory('realsense2_description'))
        # Combine both paths separated by a colon
        os.environ['GZ_SIM_RESOURCE_PATH'] = f"{franka_desc_dir}:{realsense_desc_dir}"
    except Exception:
        # Fallback if the realsense package workspace isn't sourced yet
        os.environ['GZ_SIM_RESOURCE_PATH'] = franka_desc_dir

    gazebo_empty_world = IncludeLaunchDescription(
        PathJoinSubstitution([
            FindPackageShare('ros_gz_sim'),
            'launch',
            'gz_sim.launch.py'
        ]),
        launch_arguments={'gz_args': gz_args}.items(),
    )



    # Spawn
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        namespace=namespace,
        arguments=['-topic', '/robot_description'],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            # static camera topics:
            '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',

            # Wrist Camera Topics
            '/wrist_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/wrist_camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/wrist_camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',

            # For Spawning 3D Models via Python code...
            '/world/no_shadow_empty/create@ros_gz_interfaces/srv/SpawnEntity',
            '/world/no_shadow_empty/set_pose@ros_gz_interfaces/srv/SetEntityPose',
            '/world/no_shadow_empty/remove@ros_gz_interfaces/srv/DeleteEntity',
            
            # Added bridge for live entity pose tracking from Gazebo ---
            '/model/external_camera/pose@geometry_msgs/msg/Pose[gz.msgs.Pose'
            

            ],
        output='screen'
    )


    #Publish static transform from 'world' to 'base'
    static_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_transform_publisher',
        output='log',
        # The arguments exactly match your terminal command:
        # x, y, z, yaw, pitch, roll, parent_frame, child_frame
        arguments=['0', '0', '0', '0', '0', '0', 'world', 'base'],
        parameters=[{'use_sim_time': True}] # Keep it synced with Gazebo!
    )

    launch_controller = OpaqueFunction(
        function=load_controller,
        args=[controller]
    )


#    --- NEW: Read External Camera URDF and start a State Publisher ---
    ext_cam_urdf_path = '/home/ubuntu/vision_language_path_planner/3D_models/realsense_camera/external_d435_cam.urdf'
    try:
        with open(ext_cam_urdf_path, 'r') as f:
            ext_cam_urdf_str = f.read()
    except FileNotFoundError:
        ext_cam_urdf_str = ""

    ext_cam_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='ext_camera_state_publisher',
        output='both',
        parameters=[
            {'robot_description': ext_cam_urdf_str},
            {'use_sim_time': True}
        ],
        # Remap the topic so it doesn't overwrite Franka's robot_description!
        remappings=[
            ('/robot_description', '/external_camera/robot_description')
        ]
    )



    # Execute Python TF tracker script (will publish updated camera TFs after fetching from Gazebo to make sure moving camera always has correct TF)
    tracker_path = '/home/ubuntu/vision_language_path_planner/3D_models/realsense_camera/camera_tf_tracker.py'
    live_tf_tracker = ExecuteProcess(
        cmd=['python3', '-u', tracker_path],
        output='screen'
    )

    return LaunchDescription([
        load_gripper_launch_argument,
        franka_hand_launch_argument,
        robot_type_launch_argument,
        namespace_launch_argument,
        controller_launch_argument,
        gz_args_launch_argument,
        gazebo_empty_world,
        robot_state_publisher,
        ext_cam_state_publisher,
        static_tf_node,
        spawn,
        bridge,
        live_tf_tracker,
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=spawn,
                on_exit=[launch_controller],
            )
        ),
    ])
