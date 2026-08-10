import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():

    # Environment Setup (Crucial for RealSense Meshes in Gazebo)
    try:
        realsense_desc_dir = os.path.dirname(get_package_share_directory('realsense2_description'))
        os.environ['GZ_SIM_RESOURCE_PATH'] = realsense_desc_dir
    except Exception:
        pass

    # Gazebo Arguments & Launch
    gz_args_name = 'gz_args'
    gz_args = LaunchConfiguration(gz_args_name)
    
    gz_args_launch_argument = DeclareLaunchArgument(
        gz_args_name,
        default_value='-r /home/ubuntu/vision_language_path_planner/3D_models/gz_world_sdf/no_shadow_empty.sdf',
        description='Extra args to be forwarded to gazebo'
    )
    
    gazebo_empty_world = IncludeLaunchDescription(
        PathJoinSubstitution([
            FindPackageShare('ros_gz_sim'),
            'launch',
            'gz_sim.launch.py'
        ]),
        launch_arguments={'gz_args': gz_args}.items(),
    )

    # ROS-Gazebo Bridge
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            
            # Camera topics:
            '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',

            # Services for Spawning/Moving 3D Models via Python...
            '/world/no_shadow_empty/create@ros_gz_interfaces/srv/SpawnEntity',
            '/world/no_shadow_empty/set_pose@ros_gz_interfaces/srv/SetEntityPose',
            '/world/no_shadow_empty/remove@ros_gz_interfaces/srv/DeleteEntity',
            
            # Bridge for live camera pose tracking from Gazebo sim
            '/model/external_camera/pose@geometry_msgs/msg/Pose[gz.msgs.Pose'
        ],
        output='screen'
    )

    # RViz Camera State Publisher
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
        # Remap the topic so it has its own dedicated namespace
        remappings=[
            ('/robot_description', '/external_camera/robot_description')
        ]
    )

    # Execute Python TF tracker script
    tracker_path = '/home/ubuntu/vision_language_path_planner/3D_models/realsense_camera/camera_tf_tracker.py'
    live_tf_tracker = ExecuteProcess(
        cmd=['python3', '-u', tracker_path],
        output='screen'
    )


    # Open Rviz
    rviz_config_path = 'vision_language_path_planner/3D_models/realsense_camera/external_camera.rviz'

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_path],
        parameters=[{'use_sim_time': True}], # Keeps RViz synced with Gazebo
        output='screen'
    )

    # Return the Launch Description
    return LaunchDescription([
        gz_args_launch_argument,
        gazebo_empty_world,
        ext_cam_state_publisher,
        bridge,
        rviz_node,
        live_tf_tracker,
    ])