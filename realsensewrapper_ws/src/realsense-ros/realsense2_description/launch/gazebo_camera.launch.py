import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    # 1. Path to your realsense description package
    pkg_description = get_package_share_directory('realsense2_description')
    
    # 2. Path to the modern ros_gz_sim launch script
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    # 3. Process the Xacro file into a URDF string dynamically
    xacro_file = os.path.join(pkg_description, 'urdf', 'test_d435_camera.urdf.xacro')
    robot_description_content = Command(['xacro ', xacro_file])

    # 4. Robot State Publisher Node (Needed for both RViz and Gazebo)
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_content}]
    )

    # 5. Launch Gazebo Harmonic with an empty world
    gazebo_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': '-r empty.sdf'}.items(),
    )

    # 6. Spawner Node to dynamically push the processed URDF into Gazebo
    spawn_camera = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'colored_d435_camera',
            '-topic', 'robot_description',
            '-x', '0.0',
            '-y', '0.0',
            '-z', '0.5'
        ],
        output='screen'
    )

    # 7. Add standard RViz2 for visualization
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen'
    )

    return LaunchDescription([
        robot_state_publisher,
        gazebo_sim,
        spawn_camera,
        rviz
    ])
