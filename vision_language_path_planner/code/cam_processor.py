import os
import math
import time
import random
import struct
import threading
import subprocess
import sys
import glob
import copy
from ast import literal_eval
from io import BytesIO

import torch
import numpy as np
import cv2
import open3d as o3d
import PyKDL
from PIL import Image as PIL_img
from scipy.spatial.transform import Rotation as R
from scipy.spatial import distance
from scipy import spatial

# ---- ROS 2 ----
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.qos import (QoSProfile, ReliabilityPolicy, HistoryPolicy,
                       DurabilityPolicy)
import tf2_ros
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo, CompressedImage
from geometry_msgs.msg import TransformStamped, Pose
from moveit_msgs.msg import DisplayTrajectory, RobotState, RobotTrajectory
from moveit_msgs.srv import GetCartesianPath

from numpy.lib.stride_tricks import sliding_window_view

try:
    from realsense2_camera_msgs.msg import Extrinsics
except ImportError:
    try:
        from realsense2_camera.msg import Extrinsics
    except ImportError:
        Extrinsics = None
        print("Warning: RealSense Extrinsics message not found (only needed for depth_to_color).")


def _vec(v):
    """PyKDL.Vector -> [x, y, z] (explicit indexing, safe for ROS 2 PyKDL bindings)."""
    return [v[0], v[1], v[2]]


class CameraProcessor:
    """
    A class for providing visual inspection pipeline (ROS 2 Jazzy + pymoveit2).
    It does processing and analyzing of 3D point clouds using Open3D and ROS 2.
    Provides functions for Point cloud generation from depth and color frames, filtering, clustering,
    transformation, coordinate generation, and publishing frames.
    """

    SIM_TOPICS = dict(color='/wrist_camera/image',
                      depth='/wrist_camera/depth_image',
                      info='/wrist_camera/camera_info',
                      extrinsics=None)
    PHY_TOPICS = dict(color='/realsense/color/image_raw',
                      depth='/realsense/aligned_depth_to_color/image_raw',
                      info='/realsense/aligned_depth_to_color/camera_info',
                      extrinsics='/realsense/extrinsics/depth_to_color')

    def __init__(self, samples=1, offset_y=0.13, offset_z=0.0, trim_base=0.05, manual_offset=0.0,
                 cluster_discard=0, spacing=0.01, eps=0.05, min_points=10, tgt_coord_samples=3,
                 tgt_final_trim=0.0, tgt_reverse=True, tgt_preview=True, z_offset=0.3, coord_skip=0, tgt_motion_delay=0.1,
                 selected_pose_joint=[-0.0004, -0.0906, 0.0006, -1.0642, -0.0006, 0.9526, 0.7866], 
                 dbug=False, dry_run=False, phy=False, compressed=False,
                 # ---- new ROS 2 arguments ----
                 node=None, move_group=None, topics=None, cam_frame=None, world_frame='world',
                 pose_frame=None, group_name=None, use_sim_time=None, wait_timeout=None):
        """
        :param node: Existing rclpy Node (must be spun by your executor). If None, one is created and spun
                     in a background thread.
        :param move_group: pymoveit2.MoveIt2 instance. Methods that take `move_group` fall back to this if None.
        :param topics: dict overriding any of 'color', 'depth', 'info', 'extrinsics' topic names.
        :param cam_frame: depth optical frame name. Default: sim 'wrist_camera_depth_optical_frame',
                          phy 'realsense_depth_optical_frame'.
        :param world_frame: frame used for TF lookups / published targets / collision mesh.
        :param pose_frame: frame_id for pose goals sent to MoveIt (None -> robot base link, like your sample).
        :param group_name: MoveIt planning group (None -> taken from move_group, else 'fr3_arm').
        :param use_sim_time: for the self-created node. Default: True if not phy.
        :param wait_timeout: seconds to wait for camera messages (None = wait forever, as before).
        (other parameters unchanged, see original docs)
        """
        self.samples = samples
        self.offset_y = offset_y
        self.offset_z = offset_z
        self.trim_base = trim_base
        self.manual_offset = manual_offset
        self.cluster_discard = cluster_discard
        self.spacing = spacing
        self.eps = eps
        self.min_points = min_points
        self.tgt_coord_samples = tgt_coord_samples
        self.tgt_final_trim = tgt_final_trim
        self.tgt_reverse = tgt_reverse
        self.tgt_preview = tgt_preview
        self.z_offset = z_offset
        self.coord_skip = coord_skip
        self.tgt_motion_delay = tgt_motion_delay
        self.selected_pose_joint = selected_pose_joint
        self.dbug = dbug
        self.phy = phy
        self.dry_run = dry_run
        self.compressed = compressed

        self.move_group = move_group
        self.world_frame = world_frame
        self.pose_frame = pose_frame
        self.group_name = group_name
        self.wait_timeout = wait_timeout
        self.cam_frame = cam_frame or ('realsense_depth_optical_frame' if phy else 'wrist_camera_depth_optical_frame')
        self.topics = dict(self.PHY_TOPICS if phy else self.SIM_TOPICS)
        if topics:
            self.topics.update(topics)

        self.qos_sensor = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.qos_latched = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE, 
                                      durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self._cart_client = None
        self._display_pub = None
        self.executor = None

        if dry_run == False:
            if not rclpy.ok():
                rclpy.init()
            if use_sim_time is None:
                use_sim_time = not phy
            if node is None:
                params = [Parameter('use_sim_time', Parameter.Type.BOOL, bool(use_sim_time))]
                node = Node('camera_processor', parameter_overrides=params)
                self.executor = MultiThreadedExecutor(4)
                self.executor.add_node(node)
                threading.Thread(target=self.executor.spin, daemon=True).start()
            self.node = node

            # Separate node, spun manually only inside _wait_for_message (no clash with main executor)
            self.vision_node = Node('camera_processor_vision')
            self._vision_executor = SingleThreadedExecutor()
            self._vision_executor.add_node(self.vision_node)

            self.bridge = CvBridge()
            self.tfbuffer = tf2_ros.Buffer()
            self.listener = tf2_ros.TransformListener(self.tfbuffer, self.node)
            self.br = tf2_ros.TransformBroadcaster(self.node)
            self.static_br = tf2_ros.StaticTransformBroadcaster(self.node)
            self.loop_rate = self.node.create_rate(0.5)  # Node cycle rate (in Hz).

        self.mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])

        self.front_def = [0.66268635354679917, -0.64917448455669569, -0.37338891979194477]
        self.lookat_def = [0.16328584993371112, 0.10901604638723184, 0.39735867391549773]
        self.up_def = [-0.27349211301491638, 0.25436583492870624, -0.92763143874043985]
        self.zoom_def = 1.02

    # ------------------------------------------------------------------ ROS 2 helpers
    def shutdown(self):
        """Release the nodes/executor created by this class (your own node is left alone)."""
        try:
            self._vision_executor.shutdown()
            self.vision_node.destroy_node()
        except Exception:
            pass
        if self.executor is not None:
            self.executor.shutdown()
            self.node.destroy_node()

    def _mg(self, move_group=None):
        mg = move_group if move_group is not None else self.move_group
        if mg is None:
            raise RuntimeError("No MoveIt2 instance: pass `move_group` to the method or to CameraProcessor().")
        return mg

    def _base_link(self, mg=None):
        mg = self._mg(mg)
        return getattr(mg, 'base_link_name', 'fr3_link0')

    def _wait_for_message(self, topic, msg_type, qos=None):
        """Equivalent of rospy.wait_for_message: blocks until the next message on `topic`."""
        box = {}
        sub = self.vision_node.create_subscription(
            msg_type, topic, lambda m: box.setdefault('msg', m), qos or self.qos_sensor)
        start = time.monotonic()
        try:
            while 'msg' not in box:
                self._vision_executor.spin_once(timeout_sec=0.05)
                if self.wait_timeout is not None and time.monotonic() - start > self.wait_timeout:
                    raise TimeoutError(f"No message on '{topic}' within {self.wait_timeout}s")
        finally:
            self.vision_node.destroy_subscription(sub)
        return box['msg']

    @staticmethod
    def _depth_to_uint16_mm(depth):
        """Gazebo gives 32FC1 in metres; real camera gives 16UC1 in mm. Always return uint16 mm."""
        if np.issubdtype(depth.dtype, np.floating):
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
            depth = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        return depth

    def decode_compressed_depth(self, msg):
        # Parse header
        header_size = 12
        if len(msg.data) < header_size:
            raise ValueError("CompressedDepth message too short to contain header")

        depth_format = msg.format.split(';')[0].strip()
        if depth_format != "16UC1":
            raise ValueError(f"Unsupported depth format: {depth_format}")

        # First 12 bytes: depth quantization parameters
        depth_param_bytes = msg.data[:header_size]
        raw_data = msg.data[header_size:]

        # Decode depth compression parameters
        depth_quant_a, depth_quant_b = struct.unpack("ff", depth_param_bytes[:8])
        # (We don't use these unless encoding was float-depth)

        # Decode PNG
        np_arr = np.frombuffer(raw_data, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("cv2.imdecode failed on compressedDepth PNG")

        if img.dtype != np.uint16:
            raise ValueError(f"Expected 16UC1 decoded image, got dtype={img.dtype}")

        return img

    # ------------------------------------------------------------------ camera
    def grab_frame(self):
        """
        Captures color and depth frames from the camera.

        :return: A tuple containing (color_frame, depth_frame) as OpenCV images. Depth is uint16 (mm).
        """
        if self.compressed:
            frame_color = self._wait_for_message(self.topics['color'] + '/compressed', CompressedImage)
            frame_color = np.frombuffer(frame_color.data, np.uint8)
            cv_image_color = cv2.imdecode(frame_color, cv2.IMREAD_COLOR)
            frame_depth = self._wait_for_message(self.topics['depth'] + '/compressedDepth', CompressedImage)
            cv_image_depth = self.decode_compressed_depth(frame_depth)
        else:
            frame_color = self._wait_for_message(self.topics['color'], Image)
            cv_image_color = self.bridge.imgmsg_to_cv2(frame_color, desired_encoding='rgb8')
            frame_depth = self._wait_for_message(self.topics['depth'], Image)
            cv_image_depth = self.bridge.imgmsg_to_cv2(frame_depth, desired_encoding='passthrough')
            cv_image_depth = self._depth_to_uint16_mm(cv_image_depth)

        return cv_image_color, cv_image_depth

    def get_cam_param(self, depth_to_color=False):
        """
        Retrieves camera intrinsic and extrinsic parameters.

        :param depth_to_color: Boolean flag indicating whether depth-to-color extrinsics should be returned.
        :return: Tuple (width, height, fx, fy, cx, cy, translation, rotation).
        """
        frame_depth_info = self._wait_for_message(self.topics['info'], CameraInfo)
        w, h = frame_depth_info.width, frame_depth_info.height
        fx, fy, cx, cy = frame_depth_info.k[0], frame_depth_info.k[4], frame_depth_info.k[2], frame_depth_info.k[5]

        if depth_to_color:
            if Extrinsics is None or not self.topics.get('extrinsics'):
                raise RuntimeError("Extrinsics message/topic not available (real RealSense only).")
            ext = self._wait_for_message(self.topics['extrinsics'], Extrinsics, qos=self.qos_latched)
            return w, h, fx, fy, cx, cy, ext.translation, ext.rotation
        else:
            rot = [1, 0, 0, 0, 1, 0, 0, 0, 1]
            trans = [0, 0, 0]
            return w, h, fx, fy, cx, cy, trans, rot

    def fetch_transform(self, frame1, frame2, quat=0):
        """
        Fetches the transformation between two frames.

        :param frame1: Target frame name.
        :param frame2: Source frame name.
        :param quat: If 1, returns quaternion instead of roll-pitch-yaw angles.
        :return: Translation (x, y, z) and either rotation as (rpy) or (qx, qy, qz, qw).
        """
        while True:
            try:
                trans = self.tfbuffer.lookup_transform(frame1, frame2, Time(), Duration(seconds=8.0))
                trans = trans.transform

                rot = R.from_quat([trans.rotation.x, trans.rotation.y, trans.rotation.z, trans.rotation.w])
                rpy = rot.as_euler('XYZ', degrees=True)
                break
            except tf2_ros.TransformException:
                time.sleep(0.05)
                continue
        if quat == 0:
            return trans.translation.x, trans.translation.y, trans.translation.z, rpy[0], rpy[1], rpy[2]
        else:
            return trans.translation.x, trans.translation.y, trans.translation.z, \
                   trans.rotation.x, trans.rotation.y, trans.rotation.z, trans.rotation.w

    def generate_point_cloud(self, color_frame, depth_frame, trim_z=1.0, from_depth=False, depth_scale=1000.0, align=False, Dbug=False, zoom_def=0.72):
        """
        Generates a point cloud from color and depth frames.

        :param color_frame: Color frame from the camera.
        :param depth_frame: Depth frame from the camera.
        :param trim_z: Trim value for filtering the ground. This also sets the Maximum depth threshold for depth camera. Default: 1.0
        :param from_depth: Boolean flag to generate point cloud using depth-only.
        :param depth_scale: Scaling factor for depth values.
        :param align: Align depth to color space.
        :param Dbug: Debug mode for visualization.
        :param zoom_def: Default zoom value.
        :return: Open3D point cloud object.
        """
        w, h, fx, fy, cx, cy, trans, rot = self.get_cam_param(depth_to_color=align)

        cam = o3d.camera.PinholeCameraParameters()
        cam.intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
        cam.extrinsic = np.array([
            [rot[0], rot[1], rot[2], trans[0]],
            [rot[3], rot[4], rot[5], trans[1]],
            [rot[6], rot[7], rot[8], trans[2]],
            [0., 0., 0., 1.]
        ])

        color_raw = o3d.geometry.Image(np.asarray(color_frame))
        depth_raw = o3d.geometry.Image(np.asarray(depth_frame.astype(np.uint16)))

        if not from_depth:
            rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(color_raw, depth_raw, convert_rgb_to_intensity=False)
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, cam.intrinsic, cam.extrinsic)

            #CROP TO FILTER OUT ROBOT'S SHADOW ADJUST OFFSET ACCORDINGLY
            PC_BBOX = pcd.get_axis_aligned_bounding_box()
            minB_X = PC_BBOX.min_bound[0]
            maxB_X = PC_BBOX.max_bound[0]
            minB_Y = PC_BBOX.min_bound[1]
            maxB_Y = PC_BBOX.max_bound[1]
            minB_Z = PC_BBOX.min_bound[2]
            maxB_Z = PC_BBOX.max_bound[2]

            #RAW Point cloud from depth
            if Dbug == True:
                mesh = self.mesh
                o3d.visualization.draw_geometries([pcd, mesh], window_name='01_RAW Pointcloud: from Simulated Camera', point_show_normal=True, zoom=zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

            bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=(minB_X, minB_Y, minB_Z), max_bound=(maxB_X, maxB_Y, maxB_Z - trim_z))  #filter ground part
            pcd = pcd.crop(bbox)

        else:
            #Used with real depth camera
            pcd = o3d.geometry.PointCloud.create_from_depth_image(depth_raw, cam.intrinsic, cam.extrinsic, depth_scale, trim_z, stride=1, project_valid_depth_only=True)

            #RAW Point cloud from depth
            if Dbug == True:
                mesh = self.mesh
                o3d.visualization.draw_geometries([pcd, mesh], window_name='01_RAW Pointcloud: from Real Camera', point_show_normal=True, zoom=zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

        return pcd

    def get_average_point_cloud(self, offset_y, offset_z, manual_offset, trim_base, Dbug, eval_tag=False):
        """
        Computes an averaged point cloud from multiple frames.

        :param offset_y: Offset in Y-axis.
        :param offset_z: Offset in Z-axis.
        :param manual_offset: Manual depth threshold adjustment. Used with real camera
        :param trim_base: Trim value for ground filtering.
        :param Dbug: Debug mode for visualization.
        :param eval_tag: Boolean flag to transform to world coordinates.
        :return: Filtered Open3D point cloud.
        """
        zoom_def = 1.34
        color_frame, depth_frame = self.grab_frame()

        if self.phy:
            cam_robo_depth = abs(self.fetch_transform(self.cam_frame, self._base_link(), quat=0)[2])
            downpcd = self.generate_point_cloud(color_frame, depth_frame, trim_z=manual_offset + cam_robo_depth - trim_base, from_depth=True, align=False, Dbug=Dbug)  #Take from 4cm above ground
        else:
            downpcd = self.generate_point_cloud(color_frame, depth_frame, trim_z=trim_base, from_depth=False, align=False, Dbug=Dbug)

        #CROP TO FILTER OUT ROBOT'S SHADOW ADJUST OFFSET ACCORDINGLY
        PC_BBOX = downpcd.get_axis_aligned_bounding_box()
        minB_X = PC_BBOX.min_bound[0]
        maxB_X = PC_BBOX.max_bound[0]
        minB_Y = PC_BBOX.min_bound[1]
        maxB_Y = PC_BBOX.max_bound[1]
        minB_Z = PC_BBOX.min_bound[2]
        maxB_Z = PC_BBOX.max_bound[2]

        bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=(minB_X + 0.01, minB_Y + 0.01, minB_Z), max_bound=(maxB_X - 0.01, maxB_Y - offset_y, maxB_Z - offset_z))
        downpcd = downpcd.crop(bbox)

        if eval_tag == True:
            #Fetch world to camera frame
            tf = self.fetch_transform(self.world_frame, self.cam_frame, quat=1)

            #Create 4x4 numpy transformation matrix (same result as the old PyKDL frame -> matrix)
            KDL_World_cam_frame = np.eye(4)
            KDL_World_cam_frame[:3, :3] = R.from_quat(tf[3:7]).as_matrix()
            KDL_World_cam_frame[:3, 3] = tf[:3]

            downpcd.transform(KDL_World_cam_frame)

            #CROP TO FILTER OUT ROBOT'S SHADOW ADJUST OFFSET ACCORDINGLY
            PC_BBOX = downpcd.get_axis_aligned_bounding_box()
            minB_X = PC_BBOX.min_bound[0]
            maxB_X = PC_BBOX.max_bound[0]
            minB_Y = PC_BBOX.min_bound[1]
            maxB_Y = PC_BBOX.max_bound[1]
            minB_Z = PC_BBOX.min_bound[2]
            maxB_Z = PC_BBOX.max_bound[2]

            bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=(minB_X, minB_Y, minB_Z + 0.005), max_bound=(maxB_X, maxB_Y, maxB_Z))  #Filter ground
            downpcd = downpcd.crop(bbox)

        if Dbug == True:
            mesh = self.mesh
            o3d.visualization.draw_geometries([downpcd, mesh], window_name="02_Filtered Pointcloud: Remove Ground and Robot", point_show_normal=True, zoom=zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

        return downpcd

    def load_point_cloud(self, samples, offset_y, offset_z, manual_offset, spacing, trim_base, Hide_prev=False, Dbug=False, eval_tag=False, HPR=False):
        """
        Loads and processes multiple point clouds to generate a cleaned dataset.

        :param samples: Number of point cloud frames to average.
        :param offset_y: Offset in Y-axis.
        :param offset_z: Offset in Z-axis.
        :param manual_offset: Manual depth adjustment (only for objects below the robot base / vertical scanning, else 0).
        :param spacing: Spacing for downsampling.
        :param trim_base: Ground filtering trim value.
        :param Hide_prev: Whether to hide previous visualizations. default: False
        :param Dbug: Debug mode for visualization. default: False
        :param eval_tag: Boolean flag to transform to world coordinates. Also affects how normals are generated. default: False
        :param HPR: Enable or disable Hidden Point Removal default:False
        :return: Filtered and processed point cloud.
        """
        if (Hide_prev == False or Dbug == True):
            mesh = self.mesh

        average_ptcloud = o3d.geometry.PointCloud()
        pts_cloud_tot = []
        pts_tot = []

        for _ in range(samples):
            new_pt = self.get_average_point_cloud(offset_y, offset_z, manual_offset, trim_base, Dbug, eval_tag)
            pts_cloud_tot.append(new_pt)
            pts_tot.append(len(np.asarray(new_pt.points)))

        #Collected Point clouds
        if Dbug == True:
            snip = pts_cloud_tot
            snip.append(mesh)
            o3d.visualization.draw_geometries(snip, window_name="03_Sampled Pointclouds", point_show_normal=True, zoom=self.zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

        ## Select only those point clouds that have a majority of similar "number of points" (removes outliers)
        bins = np.linspace(np.min(pts_tot), np.max(pts_tot), int(np.ceil(samples / 3)))
        digitized = np.digitize(pts_tot, bins)
        uni, count = np.unique(digitized, return_counts=True)
        unique_val = uni[np.argmax(count)]
        idx_list = np.where(digitized == unique_val)[0]

        for idx in idx_list:
            average_ptcloud += pts_cloud_tot[idx]

        if Dbug == True:
            o3d.visualization.draw_geometries([average_ptcloud, mesh], window_name="04_Filtered Pointcloud: Select valid pointclouds by majority vote", point_show_normal=True, zoom=self.zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

        if HPR:
            ## Filter out hidden points using Hidden point Removal
            diameter = np.linalg.norm(np.asarray(average_ptcloud.get_max_bound()) - np.asarray(average_ptcloud.get_min_bound()))
            cam = [0, 0, -diameter]
            radius = diameter * 100
            _, pt_map = average_ptcloud.hidden_point_removal(cam, radius)
            average_ptcloud = average_ptcloud.select_by_index(pt_map)

            if Dbug == True:
                o3d.visualization.draw_geometries([average_ptcloud, mesh], window_name="05_Filtered Pointcloud: Hidden point removal", point_show_normal=True, zoom=self.zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

        #Downsample point cloud
        average_ptcloud = average_ptcloud.voxel_down_sample(voxel_size=spacing)
        if Dbug == True:
            o3d.visualization.draw_geometries([average_ptcloud, mesh], window_name="06_Filtered Pointcloud: Downsample the pointcloud", point_show_normal=True, zoom=self.zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

        #Estimate Normals
        average_ptcloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=30))  #radius in meters
        if eval_tag:
            average_ptcloud.orient_normals_towards_camera_location(camera_location=[0, 0, 1000])
        else:
            average_ptcloud.orient_normals_towards_camera_location(camera_location=[0, 0, -1000])

        filtered_Pt_Cloud = average_ptcloud
        print("Filtered Point cloud: ", filtered_Pt_Cloud)

        if (Hide_prev == False or Dbug == True):
            o3d.visualization.draw_geometries([filtered_Pt_Cloud, mesh], window_name="07_Filtered Pointcloud: Estimate surface normals", point_show_normal=True, zoom=self.zoom_def, front=self.front_def, lookat=self.lookat_def, up=self.up_def)

        if Dbug == True:
            nor = np.array(filtered_Pt_Cloud.normals)
            pts = np.array(filtered_Pt_Cloud.points)

            #find coordinates that are closest to the center
            distance_, index = spatial.KDTree(pts).query(filtered_Pt_Cloud.get_center())

            print(distance_)
            print(index)
            print()
            print("Center Coordinates(ground truth):", filtered_Pt_Cloud.get_center())
            print("Points Coordinates(estimated center point):", pts[index])
            print("Normal Coordinates(Normal of estimated center point):", nor[index])

        return filtered_Pt_Cloud

    def cluster_point_cloud(self, original_PC, eps=0.02, min_points=10,obstacle=False):
        """
        Segments a point cloud into clusters using the DBSCAN algorithm.

        :param original_PC: Open3D point cloud object.
        :param eps: Maximum distance between points to be considered a cluster.
        :param min_points: Minimum points required to form a cluster.
        :return: List of clustered point clouds.
        """
        labels = np.array(original_PC.cluster_dbscan(eps=eps, min_points=min_points))

        uniques = np.unique(labels)
        clouds = []  # Use a list instead of np.array to store clusters

        if len(uniques) == 1 and uniques[0] == -1:
            clouds.append(original_PC)  # No valid clusters, return the original point cloud
        else:
            for label in uniques:
                if label != -1:  # Ignore noise points
                    idx = np.where(labels == label)[0]
                    cluster_pcd = original_PC.select_by_index(idx)
                    clouds.append(cluster_pcd)

        print(f"Total Number of clusters: {len(clouds)}")      
        #Filter Cluster based on settings
        if self.cluster_discard > 0 and obstacle==False:
            cld_idx_remove = []
            for cld_idx in range (len(clouds)):
                if len(np.array(clouds[cld_idx].points)) <= self.cluster_discard:
                    cld_idx_remove.append(cld_idx)
            clouds = list(np.delete(clouds, cld_idx_remove, axis=0))
            print(f"Number of clusters after filtering clusters with <= {self.cluster_discard} points: {len(clouds)}")
        return sorted(clouds, key=lambda pc: len(pc.points), reverse=True)   #clouds
        
    def getRotation(self, v1):
        """
        Computes the rotation matrix and angles from a normal vector.

        :param v1: A 3D normal vector (list or numpy array).
        :return: Tuple containing (Rotation matrix, angle_x, angle_y, angle_z).
        """
        if np.all(v1 == [0., 0., 1.]): v1 = [0, 0.00001, 0.9999]
        vec_x = [1., 0., 0.]
        vec_y = [0., 1., 0.]
        vec_z = [0., 0., 1.]

        vec1 = v1 / np.linalg.norm(v1)
        angle_x = math.acos(np.dot(vec1, vec_x))
        angle_y = math.acos(np.dot(vec1, vec_y))
        vector_z = np.cross(vec1, vec_z) / np.linalg.norm(np.cross(vec1, vec_z))
        angle_z = -(math.acos(np.dot(vec1, vec_z)))
        Rotation = R.from_rotvec(angle_z * vector_z)
        return Rotation, angle_x, angle_y, angle_z

    def generate_coordinates(self, point_cloud):
        """
        Generates 3D point coordinates in both camera and world frames.

        :param point_cloud: Open3D point cloud object with normals.
        :return: Tuple containing (Camera frame coordinates, World frame coordinates).
        """
        Camera_points_Coordinates = np.array([[0., 0., 0., 0., 0., 0., 0.]])
        world_points_Coordinates = np.array([[0., 0., 0., 0., 0., 0., 0.]])
        point_cloud_pts = np.asarray(point_cloud.points)
        point_cloud_nor = np.asarray(point_cloud.normals)

        #Fetch world to camera frame
        world_TO_cam_depth_optical = self.fetch_transform(self.world_frame, self.cam_frame, quat=1)

        KDL_World_cam_frame = PyKDL.Frame(
            PyKDL.Rotation.Quaternion(*world_TO_cam_depth_optical[3:]),
            PyKDL.Vector(*world_TO_cam_depth_optical[:3])
        )

        for index in range(len(point_cloud_pts)):
            rotat, angle_x, angle_y, angle_z = self.getRotation(-point_cloud_nor[index])
            rotat = rotat.as_matrix()

            KDL_original_plane_frame = PyKDL.Frame(
                PyKDL.Rotation(*rotat.flatten().tolist()),
                PyKDL.Vector(*[float(c) for c in point_cloud_pts[index]])
            )

            #Mirror plane frame to match camera frame's orientation
            KDL_flip_frame = PyKDL.Frame(PyKDL.Rotation.RPY(0, np.pi, 0), PyKDL.Vector(0, 0, 0))
            KDL_Camera_plane_frame = KDL_original_plane_frame * KDL_flip_frame
            KDL_trans = KDL_Camera_plane_frame.p
            KDL_ROT_quat = KDL_Camera_plane_frame.M.GetQuaternion()
            Camera_points_Coordinates = np.append(
                Camera_points_Coordinates, [[*_vec(KDL_trans), *KDL_ROT_quat]], axis=0
            )
            # World frame coordinates (World to cam X cam to plane)
            KDL_World_plane_frame = KDL_World_cam_frame * KDL_Camera_plane_frame
            KDL_trans = KDL_World_plane_frame.p
            KDL_ROT_quat = KDL_World_plane_frame.M.GetQuaternion()
            world_points_Coordinates = np.append(
                world_points_Coordinates, [[*_vec(KDL_trans), *KDL_ROT_quat]], axis=0
            )

        return np.delete(Camera_points_Coordinates, 0, axis=0), np.delete(world_points_Coordinates, 0, axis=0)

    def filter_generate_coordinates(self, result, spacing, TGT_final_trim, sample=3, remove_close_targets=True):
        """
        Filters generated coordinates based on Z-threshold and proximity.

        :param result: Open3D point cloud object.
        :param spacing: Spacing threshold for filtering.
        :param TGT_final_trim: Z-threshold for filtering points.
        :param sample: Number of samples to take (default: 3).
        :param remove_close_targets: Whether to remove close targets (default: True).
        :return: Tuple containing filtered (Camera frame coordinates, World frame coordinates).
        """
        cam_T, WC_T = self.generate_coordinates(result)
        wc_t_count = len(WC_T)
        ind = np.argwhere(WC_T[:, 2] < TGT_final_trim).flatten()
        WC_T = np.delete(WC_T, ind, axis=0)
        cam_T = np.delete(cam_T, ind, axis=0)
        print("Number of Targets eliminated due to Z thresholding:", wc_t_count - len(WC_T))

        if remove_close_targets and len(WC_T) > 3:  #Triggers if point cloud has more than 3 pts.
            i = 0
            while i < len(WC_T) - 1:
                dis = distance.euclidean(WC_T[i, :3], WC_T[i + 1, :3])
                if dis < 2 * spacing:
                    WC_T = np.delete(WC_T, i, axis=0)
                    cam_T = np.delete(cam_T, i, axis=0)
                else:
                    i += 1

        return cam_T, WC_T

    def generate_final_coordinates(self, world_coords, z_offset, eef_link, coord_skip=3):
        """
        Converts world coordinates to final target coordinates for both the camera and the end-effector (EEF).

        :param world_coords: Numpy array of world coordinates [x, y, z, qx, qy, qz, qw].
        :param z_offset: Offset in the Z direction for adjustment.
        :param eef_link: Name of the end-effector link.
        :param coord_skip: Step size for selecting waypoints (default: 3).
        :return: Tuple containing (Camera target coordinates, EEF target coordinates, Filtered world coordinates).
        """
        Cam_target_final_coordinates = []
        EEF_target_final_coordinates = []
        wc_new = []

        #Fetch transform between eef link (tcp) and optical depth cam
        transform_eef_camera_depth = self.fetch_transform(self.cam_frame, eef_link, quat=1)

        for id_x in range(0, len(world_coords), coord_skip):
            transform_world_plane = world_coords[id_x]
            wc_new.append(transform_world_plane)

            KDL_original_plane_frame = PyKDL.Frame(
                PyKDL.Rotation.Quaternion(*transform_world_plane[3:]),
                PyKDL.Vector(*[float(c) for c in transform_world_plane[:3]])
            )

            # Apply the Z offset, update original plane frame to new location
            trans_x, trans_y, trans_z = _vec(KDL_original_plane_frame * PyKDL.Vector(0, 0, z_offset))
            KDL_original_plane_frame.p = PyKDL.Vector(trans_x, trans_y, trans_z)

            # Mirror the plane frame to match the camera frame
            KDL_flip_frame = PyKDL.Frame(PyKDL.Rotation.RPY(np.pi, 0., np.pi), PyKDL.Vector(0, 0, 0))
            KDL_final_frame = KDL_original_plane_frame * KDL_flip_frame

            KDL_trans = KDL_final_frame.p
            KDL_ROT_quat = KDL_final_frame.M.GetQuaternion()
            final_coordinates = [KDL_trans[0], KDL_trans[1], KDL_trans[2], KDL_ROT_quat[0], KDL_ROT_quat[1], KDL_ROT_quat[2], KDL_ROT_quat[3]]
            Cam_target_final_coordinates.append(final_coordinates)

            # Convert from camera to EEF coordinates
            KDL_eef_cam_frame = PyKDL.Frame(
                PyKDL.Rotation.Quaternion(*transform_eef_camera_depth[3:]),
                PyKDL.Vector(*transform_eef_camera_depth[:3])
            )

            KDL_final_frame = KDL_original_plane_frame * KDL_flip_frame * KDL_eef_cam_frame
            KDL_trans = KDL_final_frame.p
            KDL_ROT_quat = KDL_final_frame.M.GetQuaternion()
            final_coordinates = [KDL_trans[0], KDL_trans[1], KDL_trans[2], KDL_ROT_quat[0], KDL_ROT_quat[1], KDL_ROT_quat[2], KDL_ROT_quat[3]]
            EEF_target_final_coordinates.append(final_coordinates)

        wc_new = np.array(wc_new)
        return Cam_target_final_coordinates, EEF_target_final_coordinates, wc_new

    def publish_coordinates(self, Coordinates, parent_name, child_name, static=False):
        """
        Publishes transformation frames in ROS 2.

        :param Coordinates: List of coordinate frames to publish (format: [[x, y, z, qx, qy, qz, qw], ...]).
        :param parent_name: Name of the parent frame.
        :param child_name: Name of the child frame.
        :param static: Whether the transformation is static (default: False).
        """
        for index, coord in enumerate(Coordinates):
            transform = TransformStamped()
            transform.header.stamp = self.node.get_clock().now().to_msg()
            transform.header.frame_id = parent_name
            transform.child_frame_id = f"{child_name}_static_{index}" if static else f"{child_name}_{index}"

            transform.transform.translation.x = float(coord[0])
            transform.transform.translation.y = float(coord[1])
            transform.transform.translation.z = float(coord[2])
            transform.transform.rotation.x = float(coord[3])
            transform.transform.rotation.y = float(coord[4])
            transform.transform.rotation.z = float(coord[5])
            transform.transform.rotation.w = float(coord[6])

            if static:
                self.static_br.sendTransform(transform)
            else:
                self.br.sendTransform(transform)

            time.sleep(0.001)

    # ------------------------------------------------------------------ MoveIt 2 (pymoveit2)
    def get_planning_frame(self, move_group=None):
        """Returns the planning/base frame of the robot (pymoveit2 uses the base link)."""
        return self._base_link(move_group)

    def get_end_effector_link(self, move_group=None):
        """Returns the end-effector link name."""
        return self._mg(move_group).end_effector_name

    def get_group_names(self, robot=None):
        """pymoveit2 is bound to one planning group; returns it as a list."""
        mg = self._mg(robot)
        return [getattr(mg, 'group_name', None) or self.group_name or 'fr3_arm']

    def get_robot_state(self, robot=None):
        """Returns the latest sensor_msgs/JointState received by pymoveit2 (None if nothing received yet)."""
        return self._mg(robot).joint_state

    def _get_cartesian_client(self):
        if self._cart_client is None:
            if not hasattr(self, '_cart_cbg'):
                self._cart_cbg = ReentrantCallbackGroup()
            self._cart_client = self.node.create_client(GetCartesianPath, 'compute_cartesian_path', callback_group=self._cart_cbg)
        return self._cart_client
    
    def plan_cartesian_path(self, move_group, Batch_Profiles, eef_step=0.01,
                            jump_threshold=0.0, velocity_scale=0.1,
                            acceleration_scale=0.1, avoid_collisions=True,
                            timeout=30.0):
        mg = self._mg(move_group)
    
        waypoints = []
        for profile in Batch_Profiles:
            for tgt in profile[1]:
                pose_goal = Pose()
                pose_goal.position.x = float(tgt[0])
                pose_goal.position.y = float(tgt[1])
                pose_goal.position.z = float(tgt[2])
                pose_goal.orientation.x = float(tgt[3])
                pose_goal.orientation.y = float(tgt[4])
                pose_goal.orientation.z = float(tgt[5])
                pose_goal.orientation.w = float(tgt[6])
                waypoints.append(pose_goal)
    
        frame = self.pose_frame or self._base_link(mg)
        print(f"[cart] {len(waypoints)} waypoints, frame='{frame}', "
              f"eef_step={eef_step}, avoid_collisions={avoid_collisions}")
    
        client = self._get_cartesian_client()
        if not client.service_is_ready() and not client.wait_for_service(timeout_sec=5.0):
            print("[cart] compute_cartesian_path not available (is move_group running?)")
            return None, 0.0
    
        req = GetCartesianPath.Request()
        req.header.frame_id = frame
        req.header.stamp = self.node.get_clock().now().to_msg()   # was unset (zero)
        req.start_state = RobotState()
        req.start_state.is_diff = False
        js = mg.joint_state
        if js is not None:
            req.start_state.joint_state = copy.deepcopy(js)        # don't share pymoveit2's message
        req.group_name = getattr(mg, 'group_name', None) or self.group_name or 'fr3_arm'
        req.link_name = mg.end_effector_name
        req.waypoints = waypoints
        req.max_step = float(eef_step)
        req.jump_threshold = float(jump_threshold)
        req.avoid_collisions = bool(avoid_collisions)
        req.max_velocity_scaling_factor = float(velocity_scale)
        req.max_acceleration_scaling_factor = float(acceleration_scale)
    
        future = client.call_async(req)
        t0 = time.monotonic()
        while not future.done():
            if time.monotonic() - t0 > timeout:
                print(f"[cart] no response after {timeout:.0f}s — move_group did not answer. "
                      f"Check the move_group terminal and whether a trajectory is still executing.")
                return None, 0.0
            time.sleep(0.01)
    
        if future.exception() is not None:
            print(f"[cart] service call raised: {future.exception()}")
            return None, 0.0
    
        res = future.result()
        if res is None:
            print("[cart] empty response")
            return None, 0.0
    
        print(f"[cart] error_code={res.error_code.val} fraction={res.fraction:.4f}")
        if res.error_code.val != 1:      # 1 == SUCCESS
            return None, res.fraction
    
        return res.solution.joint_trajectory, res.fraction

    def display_trajectory(self, move_group, display_trajectory_publisher, plan):
        """
        Displays the planned trajectory in RViz.

        :param move_group: pymoveit2.MoveIt2 (None -> self.move_group).
        :param robot: unused (kept for compatibility).
        :param display_trajectory_publisher: publisher of DisplayTrajectory; if None, '/display_planned_path' is used.
        :param plan: The planned trajectory (JointTrajectory).
        """
        mg = self._mg(move_group)
        if display_trajectory_publisher is None:
            if self._display_pub is None:
                self._display_pub = self.node.create_publisher(DisplayTrajectory, '/display_planned_path', 10)
            display_trajectory_publisher = self._display_pub
        display_trajectory = DisplayTrajectory()
        display_trajectory.trajectory_start = RobotState(joint_state=mg.joint_state)
        display_trajectory.trajectory.append(RobotTrajectory(joint_trajectory=plan))
        display_trajectory_publisher.publish(display_trajectory)

    def execute_plan(self, move_group, plan, wait=False):
        """
        Executes a pre-planned trajectory (non-blocking by default, like before).

        :param move_group: pymoveit2.MoveIt2 (None -> self.move_group).
        :param plan: The planned trajectory (JointTrajectory).
        :param wait: Block until execution finishes.
        """
        mg = self._mg(move_group)
        mg.execute(plan)
        if wait:
            return mg.wait_until_executed()

    def go_to_starting_position(self, move_group, collision_avoidance=True):
        """
        Moves robot to initial position. Default position is initial_coordinates_down_high_joint
        """
        self.go_to_joint_state(move_group, self.selected_pose_joint)
        if collision_avoidance:
            self.update_collision_scene(alpha=0, flip=False, obstacle=True, move_group=move_group)


    def go_to_pose(self, move_group, selected_pose_joint, collision_avoidance=True):
        """
        Moves robot to initial position. Default position is initial_coordinates_down_high_joint
        """
        self.go_to_joint_state(move_group, selected_pose_joint)
        if collision_avoidance:
            self.update_collision_scene(alpha=0, flip=False, obstacle=True, move_group=move_group)

    
    def stop_robot(self, move_group=None):
        """
        Stops robot motion.
        """
        mg = self._mg(move_group)
        mg.cancel_execution()
        #mg.stop_all_trajectory_execution()
        mg.clear_goal_constraints()
        
    def validate_target(self, move_group, coord, plan_time=0.5):
        """
        Validates and checks if targets are reachable.

        :param move_group: pymoveit2.MoveIt2 (None -> self.move_group).
        :param coord: List containing [x, y, z, qx, qy, qz, qw].
        :param plan_time (optional): Planning time to find solution. Default: 0.5
        :return: Boolean indicating whether the plan was successful.
        """
        mg = self._mg(move_group)
        mg.allowed_planning_time = plan_time
        
        # Use the cached joint state instead of waiting for a brand new one
        current_state = mg.joint_state
        
        traj = mg.plan(
            position=[float(c) for c in coord[:3]],
            quat_xyzw=[float(c) for c in coord[3:7]],
            frame_id=self.pose_frame,
            start_joint_state=current_state
        )
        return traj is not None
        
    def filter_targets(self, move_group, Batch_Profiles, plan_time=0.5):
        """
        Checks if targets are reachable and removes unreachable targets.

        :param move_group: pymoveit2.MoveIt2 (None -> self.move_group).
        :param Batch_Profiles: List containing multiple profiles.
                    Format:
                    Batch_Profiles = [prof0, prof1,...]
                    > prof0 = [cam_tgts, eef_tgts]
                    >> cam_tgts = [cam_tgt0, cam_tgt1,...]
                    >> eef_tgts = [eef_tgt0, eef_tgt1,...]
                    >>> cam_tgt0 = [x, y, z, qx, qy, qz, qw]
                    >>> eef_tgt0 = [x, y, z, qx, qy, qz, qw]
        :param plan_time (optional): Planning time to find solution. Default: 0.5
        :return: Filtered Batch_Profiles containing only reachable targets.
        """
        filtered_Batch_Profiles = []
        for profile in Batch_Profiles:
            cam_tgts = profile[0]
            eef_tgts = profile[1]
            new_cam_tgts = []
            new_eef_tgts = []
            for id_x in range(0, len(eef_tgts)):
                success = self.validate_target(move_group, eef_tgts[id_x], plan_time=plan_time)
                if success:
                    new_cam_tgts.append(cam_tgts[id_x])
                    new_eef_tgts.append(eef_tgts[id_x])

            if len(new_cam_tgts) and len(new_eef_tgts) > 0:
                filtered_Batch_Profiles.append([new_cam_tgts, new_eef_tgts])

        return filtered_Batch_Profiles

    def _ee_pose(self, mg):
        """Current EEF pose in self.pose_frame (from TF), as (pos[3], quat_xyzw[4]) or None."""
        try:
            tf = self.tfbuffer.lookup_transform(self.pose_frame or self._base_link(mg), mg.end_effector_name, Time())
        except Exception:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return np.array([t.x, t.y, t.z]), np.array([q.x, q.y, q.z, q.w])
    
    def _joints(self, mg):
        js = mg.joint_state
        if js is None:
            return None
        d = dict(zip(js.name, js.position))
        try:
            return np.array([d[n] for n in mg.joint_names])
        except KeyError:
            return np.array(js.position[:7])
    
    def _wait_reached(self, mg, goal_pose=None, goal_joints=None, pos_tol=0.002,
                      ang_tol=0.02, joint_tol=0.003, stall_timeout=4.0,
                      timeout=120.0, settle_tol=2e-4):
        """Block until the arm is at the goal (and still). Returns True/False."""
        t0 = last_move = time.monotonic()
        prev = self._joints(mg)
        while time.monotonic() - t0 < timeout:
            time.sleep(0.05)
            cur = self._joints(mg)
            moving = (prev is not None and cur is not None and
                      np.max(np.abs(cur - prev)) > settle_tol)
            if moving:
                last_move = time.monotonic()
            prev = cur
    
            reached = False
            if goal_pose is not None:
                ee = self._ee_pose(mg)
                if ee is not None:
                    gp = np.asarray(goal_pose[:3], float)
                    gq = np.asarray(goal_pose[3:7], float)
                    gq = gq / np.linalg.norm(gq)
                    ang = 2 * np.arccos(min(1.0, abs(float(np.dot(ee[1], gq)))))
                    reached = np.linalg.norm(ee[0] - gp) < pos_tol and ang < ang_tol
            elif goal_joints is not None and cur is not None:
                reached = np.max(np.abs(cur - np.asarray(goal_joints, float))) < joint_tol
    
            if reached and not moving:
                time.sleep(0.1)          # let controller settle
                return True
            # not moving for a while and still not at the goal -> planning/execution failed
            if not moving and time.monotonic() - last_move > stall_timeout:
                print("[motion] arm stopped short of the target (plan or execution failed)")
                return False
        print("[motion] timeout waiting for target")
        return False
    
    def go_to_coord_goal(self, move_group, coord, **tol):
        """
        Moves the robot to a specified coordinate goal (blocking).

        :param coord: List containing [x, y, z, qx, qy, qz, qw].
        :return: Boolean indicating whether the motion was successful.
        """
        mg = self._mg(move_group)
        mg.move_to_pose(position=[float(c) for c in coord[:3]],
                        quat_xyzw=[float(c) for c in coord[3:7]],
                        frame_id=self.pose_frame, cartesian=True)
        return self._wait_reached(mg, goal_pose=coord, **tol)
    
    def go_to_joint_state(self, move_group, joint_goal, **tol):
        """
        Moves the robot to a specified joint state (blocking).

        :param joint_goal: List of target joint values (7 for FR3).
        :return: Boolean indicating whether the motion was successful.
        """
        mg = self._mg(move_group)
        mg.move_to_configuration([float(j) for j in joint_goal])
        return self._wait_reached(mg, goal_joints=joint_goal, **tol)


    def create_robot_targets(self, move_group, profiles, plan_time=0.1, remove_close_targets=False):
        # create robot targets
        Batch_Profiles = []
        for idx, profile in enumerate(profiles, start=1):
            points = np.asarray(profile.points)
            print(f"Profile {idx} with {len(points)} points")
            _, world_coords = self.filter_generate_coordinates(profile, spacing=self.spacing, TGT_final_trim=self.tgt_final_trim, sample=self.tgt_coord_samples, remove_close_targets=remove_close_targets)
            print(f"Pointcloud coordinates: {len(world_coords)}")
            if self.tgt_reverse:
                world_coords = world_coords[::-1]
            eef_link = self.get_end_effector_link(move_group)
            cam_tgt, eef_tgt, wc_new = self.generate_final_coordinates(world_coords, self.z_offset, eef_link, self.coord_skip)
            print(f"EEF coordinates after filter: {len(eef_tgt)}\n")
            Batch_Profiles.append([cam_tgt, eef_tgt])

        # remove unreachable targets
        Batch_Profiles = self.filter_targets(move_group, Batch_Profiles, plan_time)
        if len(Batch_Profiles) > 0:
            cam_targets = [np.array(cam_tgt) for cam_tgt, _ in Batch_Profiles]
            merged_targets = np.vstack(cam_targets)
            print(f"Total Targets after removing unreachable targets: {len(merged_targets)} From {len(Batch_Profiles)} Profiles.")
            if self.tgt_preview:
                self.publish_coordinates(merged_targets, self.world_frame, "Camera_Target", static=False)
        else:
            print("Warning! All targets out of robot's reach.")

        return Batch_Profiles

    def move_through_targets(self, move_group, Batch_Profiles):
        #move through targets one at a time.
        print("moving through targets.")
        for coords in Batch_Profiles:
            cam_tgt, eef_tgt = coords[0], coords[1]
            for id_x in range(len(eef_tgt)):
                self.publish_coordinates([cam_tgt[id_x]], self.world_frame, 'Camera_Target', static=False)
                t = time.time()
                ok = self.go_to_coord_goal(move_group, eef_tgt[id_x])
                print(f"Target {id_x+1}: ok={ok}, {time.time()-t:.1f}s")
                if not ok:
                    break
                time.sleep(self.tgt_motion_delay)

    
    def visualize_point_clouds(self, point_clouds, window_name="Point Cloud Visualization"):
        """
        Visualize point clouds using Open3D with different colors and keyboard controls.

        Controls: 'R' show all, 'Q' quit.

        :param point_clouds: A single Open3D PointCloud or a list of PointClouds.
        :param window_name: Name of the visualization window.
        """
        if not isinstance(point_clouds, list):
            point_clouds = [point_clouds]

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name)

        mesh_frame = self.mesh

        colored_clouds = []
        for pc in point_clouds:
            pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=30))
            pc.orient_normals_towards_camera_location(camera_location=[0, 0, 0])
            pc.normals = o3d.utility.Vector3dVector(np.asarray(pc.normals) * 0.1)
            color = [random.uniform(0, 1), random.uniform(0, 1), random.uniform(0, 1)]
            pc.paint_uniform_color(color)
            colored_clouds.append(pc)

        index = [0]  # mutable so callbacks can modify it

        def update_view():
            vis.clear_geometries()
            vis.add_geometry(mesh_frame)
            vis.add_geometry(colored_clouds[index[0]])
            vis.poll_events()
            vis.update_renderer()

        def reset_view(vis):
            vis.clear_geometries()
            vis.add_geometry(mesh_frame)
            for pc in colored_clouds:
                vis.add_geometry(pc)
            vis.poll_events()
            vis.update_renderer()

        vis.register_key_callback(ord("R"), reset_view)
        vis.register_key_callback(ord("Q"), lambda vis: vis.destroy_window())

        update_view()
        vis.run()

    def array_to_data(self, array):
        im = PIL_img.fromarray(array)
        output_buffer = BytesIO()
        im.save(output_buffer, format="PNG")
        data = output_buffer.getvalue()
        return data

    def fetch_cloud_image(self, pointCloud, RX=0, RY=0, RZ=0):
        mesh = self.mesh
        mesh_pc = mesh.sample_points_uniformly(number_of_points=10000, use_triangle_normal=False)
        tmp_cloud = copy.deepcopy(pointCloud)  # To avoid overwriting the original point cloud

        tmp_cloud += mesh_pc
        tmp_Rot = pointCloud.get_rotation_matrix_from_xyz((np.radians(RX), np.radians(RY), np.radians(RZ)))

        tmp_cloud.rotate(tmp_Rot, center=(0, 0, 0))

        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=640, height=480)
        vis.add_geometry(tmp_cloud)
        vis.poll_events()
        vis.update_renderer()
        color = vis.capture_screen_float_buffer(True)
        vis.destroy_window()
        color = (255.0 * np.asarray(color)).astype(np.uint8)
        color = self.array_to_data(color)  # Format according to the GUI requirements
        return color

    def new_world_coordinates(self, world_coords, eef_link, new_z_offset=0.0, old_z_offset=0.0, coord_skip=1):
        """
        Computes new world coordinates by applying a Z-offset.

        :param world_coords: List of world coordinates.
        :param eef_link: End-effector link.
        :param new_z_offset: New Z-offset to be applied.
        :param old_z_offset: Previous Z-offset.
        :param coord_skip: Step size for selecting waypoints.
        :return: List of updated world coordinates.
        """
        z_offset = new_z_offset
        new_world_coordinates_store = []

        for id_x in range(0, len(world_coords), coord_skip):
            transform_world_plane = world_coords[id_x]
            KDL_original_plane_frame = PyKDL.Frame(
                PyKDL.Rotation.Quaternion(*transform_world_plane[3:]),
                PyKDL.Vector(*[float(c) for c in transform_world_plane[:3]])
            )

            trans_x, trans_y, trans_z = _vec(KDL_original_plane_frame * PyKDL.Vector(0, 0, z_offset))  #Add offset
            KDL_original_plane_frame.p = PyKDL.Vector(trans_x, trans_y, trans_z)

            KDL_final_frame = KDL_original_plane_frame
            KDL_trans = KDL_final_frame.p
            KDL_ROT_quat = KDL_final_frame.M.GetQuaternion()
            final_coordinates = [KDL_trans[0], KDL_trans[1], KDL_trans[2], KDL_ROT_quat[0], KDL_ROT_quat[1],
                                 KDL_ROT_quat[2], KDL_ROT_quat[3]]

            new_world_coordinates_store.append(final_coordinates)

        return new_world_coordinates_store


    # ------------------------------------------------------------------ collision scene (pymoveit2)
    MESH_ID = "pointcloud_mesh"

    def clear_collision_scene(self, move_group=None):
        mg = self._mg(move_group)
        if hasattr(mg, 'clear_all_collision_objects'):
            mg.clear_all_collision_objects()
        else:
            mg.remove_collision_mesh(self.MESH_ID)
        print("Scene cleared!\nObstacle avoidance deactivated!")

    def _add_mesh_to_scene(self, mg, mesh_file="mesh.stl"):
        """Replaces the old `add_to_scene.py` subprocess (requires `trimesh`)."""
        mg.add_collision_mesh(filepath=os.path.abspath(mesh_file), id=self.MESH_ID,
                              position=(0.0, 0.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                              frame_id=self.world_frame)
        time.sleep(0.5)  # scene update is asynchronous

    def update_collision_scene(self, alpha=0, flip=False, obstacle=True, move_group=None):
        mg = self._mg(move_group)
        self.clear_collision_scene(move_group=mg)
        object_mesh = o3d.geometry.TriangleMesh()
        radii = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.1]

        if self.phy:
            pcd = self.load_point_cloud(self.samples, self.offset_y, self.offset_z, self.manual_offset, 0.01, 0.0, Hide_prev=True, Dbug=False, eval_tag=True)  #eval_tag :generates wrt world
        else:
            pcd = self.load_point_cloud(self.samples, self.offset_y, self.offset_z, self.manual_offset, 0.01, self.trim_base, Hide_prev=True, Dbug=False, eval_tag=True)  #eval_tag :generates wrt world
        print(f"Created collision cloud with {len(pcd.points)} points.")
        if flip:
            pcd.normals = o3d.utility.Vector3dVector(-np.asarray(pcd.normals))  #Orient normals outwards

        results = self.cluster_point_cloud(pcd, eps=self.eps, min_points=self.min_points, obstacle=obstacle)  #your existing method

        if alpha > 0:
            print(f"Using Alpha shapes.  alpha={alpha:.3f}")

            for result in results:
                tetra_mesh, pt_map = o3d.geometry.TetraMesh.create_from_point_cloud(result)
                mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(result, alpha, tetra_mesh, pt_map)
                object_mesh += mesh
                object_mesh.compute_vertex_normals()
        else:
            for result in results:
                object_mesh += o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(result, o3d.utility.DoubleVector(radii))

            object_mesh.compute_vertex_normals()
        # Save mesh to a temporary file
        o3d.io.write_triangle_mesh("mesh.stl", object_mesh)

        # Add to planning scene
        self._add_mesh_to_scene(mg, "mesh.stl")
        print("Scene updated!\nObstacle avoidance active!")

    def create_mesh(self, alpha=0, flip=False, obstacle=True):
        object_mesh = o3d.geometry.TriangleMesh()
        radii = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.1]

        pcd = self.load_point_cloud(self.samples, self.offset_y, self.offset_z, self.manual_offset, 0.01, self.trim_base, Hide_prev=True, Dbug=False, eval_tag=True)  #eval_tag :generates wrt world
        print(f"Created collision cloud with {len(pcd.points)} points.")
        if flip:
            pcd.normals = o3d.utility.Vector3dVector(-np.asarray(pcd.normals))  #Orient normals outwards

        results = self.cluster_point_cloud(pcd, eps=self.eps, min_points=self.min_points, obstacle=obstacle)  #your existing method

        if alpha > 0:
            print(f"Using Alpha shapes.  alpha={alpha:.3f}")

            for result in results:
                tetra_mesh, pt_map = o3d.geometry.TetraMesh.create_from_point_cloud(result)
                mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(result, alpha, tetra_mesh, pt_map)
                object_mesh += mesh
                object_mesh.compute_vertex_normals()
        else:
            for result in results:
                object_mesh += o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(result, o3d.utility.DoubleVector(radii))

            object_mesh.compute_vertex_normals()
        # Save mesh to a temporary file
        o3d.io.write_triangle_mesh("mesh.stl", object_mesh)

    #-------------------------------------------------------------------------------------------------------------------  
    # Functions to extract Filter, Interpolate, downsample, get normals and convert pixels to 3D pointcloud
    # Ordered raster pixel -> densified -> mask-filtered -> ordered 3D points.
    # Order is preserved at every step: only index-based / boolean-mask operations are used.
    # ------------------------------------------------------------------------------------------
    # 1. Densify: fill in every pixel between consecutive waypoints, in order
    # ----------------------------------------------------------------------------
    def _line_pixels(self, p0, p1):
        """All integer pixels on the straight line p0 -> p1 (inclusive), ordered
        from p0 to p1. Points are (x, y) = (col, row)."""
        x0, y0 = p0
        x1, y1 = p1
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1  # number of pixels on the line
        xs = np.rint(np.linspace(x0, x1, n)).astype(int)
        ys = np.rint(np.linspace(y0, y1, n)).astype(int)
        return np.stack([xs, ys], axis=1)
    
    def _densify_path(self, points, interpolate=True):
        """points: sequence of (x, y) waypoints, in order.
        interpolate=True : returns every pixel along the polyline, in order.
        interpolate=False: returns only the waypoints themselves (rounded to ints).
        Either way there are no consecutive duplicates."""
        pts = np.asarray(points, dtype=float)
        if len(pts) == 1:
            return np.rint(pts).astype(int)
    
        if not interpolate:
            path = np.rint(pts).astype(int)
            keep = np.ones(len(path), dtype=bool)
            keep[1:] = np.any(path[1:] != path[:-1], axis=1)
            return path[keep]
    
        segments = []
        for i in range(len(pts) - 1):
            seg = self._line_pixels(pts[i], pts[i + 1])
            if i > 0:
                seg = seg[1:]  # drop first pixel: it equals the previous segment's last
            segments.append(seg)
        path = np.concatenate(segments, axis=0)
    
        # safety: remove any consecutive duplicates (e.g. repeated waypoints)
        keep = np.ones(len(path), dtype=bool)
        keep[1:] = np.any(path[1:] != path[:-1], axis=1)
        return path[keep]

    # ----------------------------------------------------------------------------
    # 2. Mask filter (keeps order)
    # ----------------------------------------------------------------------------
    def _erode_mask(self, mask, erode_px=0):
        """Shrink a bool mask by erode_px pixels (4-connected), numpy only."""
        for _ in range(erode_px):
            p = np.pad(mask, 1, constant_values=False)
            mask = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        return mask
    
    
    def _mask_from_sam(self, sam_output, instance=None, erode_px=0):
        """Convert the SAM output dict ({'masks': tensor (N,H,W), 'boxes', 'scores'})
        into a single (H, W) bool numpy array.
    
        instance=None  -> use the highest-scoring mask
        instance=int   -> use that mask index
        instance="all" -> union of all masks
        """
        masks = sam_output["masks"]
        if hasattr(masks, "detach"):                 # torch tensor (possibly on cuda)
            masks = masks.detach().cpu().numpy()
        masks = np.asarray(masks)
        if masks.ndim == 2:                          # single (H, W) mask
            masks = masks[None]
        elif masks.ndim == 4:                        # (N, 1, H, W) -> (N, H, W)
            masks = masks[:, 0]
    
        if isinstance(instance, str) and instance == "all":
            mask = masks.astype(bool).any(axis=0)
        else:
            if instance is None:
                scores = sam_output.get("scores")
                if scores is not None and len(scores) == len(masks):
                    scores = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
                    instance = int(np.argmax(scores))
                else:
                    instance = 0
            mask = masks[instance].astype(bool)
    
        return self._erode_mask(mask, erode_px)
    
    
    def _load_mask(self, mask_path, erode_px=0):
        """Load a mask from an image file (any non-zero pixel = inside)."""
        m = np.asarray(o3d.io.read_image(str(mask_path)))
        if m.ndim == 3:
            m = m[..., 0]
        return self._erode_mask(m > 0, erode_px)
    
    
    def _filter_by_mask(self, path, mask):
        """Keep only pixels inside the mask (and inside the image). Order preserved."""
        h, w = mask.shape
        x, y = path[:, 0], path[:, 1]
        in_img = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        keep = np.zeros(len(path), dtype=bool)
        keep[in_img] = mask[y[in_img], x[in_img]]
        return path[keep]
        
    def _mask_kp_coord(self, coord, mask, idx=0):
        x = coord[0]
        y = coord[1]
        mask_2d = mask['masks'][idx] # Extract the 2D mask (assuming index 0)
        
        # Check if the point is outside
        if mask_2d[y, x] == 0:
            inside_pixels = torch.nonzero(mask_2d) # Get all [y, x] coordinates where the mask is active (1)
            if inside_pixels.numel() == 0:
                print("The mask is completely empty (no inside pixels).")
            else:
                query_point = torch.tensor([y, x], device=mask_2d.device, dtype=torch.float32)
                distances = torch.norm(inside_pixels.float() - query_point, dim=1)
                nearest_index = torch.argmin(distances) # Find the index of the minimum distance
                nearest_y = inside_pixels[nearest_index][0].item() #Extract the nearest coordinate
                nearest_x = inside_pixels[nearest_index][1].item()
                min_distance = distances[nearest_index].item()
                # print(f"Point is outside. Nearest inside pixel is at x={nearest_x}, y={nearest_y} Distance to border: {min_distance:.2f} pixels")
                return([(nearest_x, nearest_y)])
        else:
            # print(f"Point (x={x}, y={y}) is inside the mask.")
            return([(x, y)])    
    
    # ----------------------------------------------------------------------------
    # 3. Pixels + depth -> ordered 3D points
    # ----------------------------------------------------------------------------
    def _pixels_to_points(self, path, depth_m, fx, fy, cx, cy, z_min=0.0, z_max=np.inf, z=None):
        """Back-project ordered pixels using the pinhole model (identical to what
        Open3D's create_from_rgbd_image does). Pixels with invalid depth (0 or
        outside [z_min, z_max]) are dropped; the rest stay in order.
    
        Returns (points Nx3, valid_pixels Nx2) with row i of both corresponding."""
        u, v = path[:, 0], path[:, 1]
        if z is None:
            z = depth_m[v, u]
        valid = (z > z_min) & (z <= z_max) & np.isfinite(z)
        u, v, z = u[valid], v[valid], z[valid]
    
        X = (u - cx) * z / fx
        Y = (v - cy) * z / fy
        return np.stack([X, Y, z], axis=1), path[valid]
    
    
    def _depth_edge_keep(self, path, depth_m, win=2, max_range=0.01):
        """Bool array: True for path pixels whose (2*win+1)^2 depth neighbourhood is
        flat (max-min <= max_range metres) and has no missing depth. Pixels on object
        borders / depth discontinuities typically read background depth and fail this.
        Increase max_range for steeply tilted surfaces."""
        keep = np.zeros(len(path), dtype=bool)
        for i, (x, y) in enumerate(path):
            patch = depth_m[max(y - win, 0): y + win + 1, max(x - win, 0): x + win + 1]
            if np.any(patch <= 0):
                continue
            keep[i] = (patch.max() - patch.min()) <= max_range
        return keep
    
    
    def _filter_depth_outliers(self, z, window=7, tol=0.01, mode="replace"):
        
        """Order-preserving outlier handling on the depth values along the path.
        A running median over `window` consecutive path points estimates the local
        surface depth; points deviating by more than `tol` metres are outliers.
          mode="replace": outlier depth is set to the running median (no points lost)
          mode="drop"   : outlier points are removed (leaves gaps in the path)
        Returns (z_clean, keep_mask)."""

        window = int(window) | 1                      # force odd
        half = window // 2
        zp = np.pad(z, half, mode="edge")
        med = np.median(sliding_window_view(zp, window), axis=1)
        bad = np.abs(z - med) > tol
        if mode == "drop":
            return z[~bad], ~bad
        z_clean = z.copy()
        z_clean[bad] = med[bad]
        return z_clean, np.ones(len(z), dtype=bool)
    
    
    def _report_large_steps(self, points, max_step=0.03):
        """Print indices where consecutive 3D points are further apart than max_step
        (metres): possible outliers or gaps. Returns those indices i (step i -> i+1)."""
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        idx = np.nonzero(steps > max_step)[0]
        if len(idx):
            print(f"warning: {len(idx)} jumps > {max_step} m between consecutive points, "
                  f"at indices {idx.tolist()} (consider splitting the path there)")
        return idx
    
    
    def _downsample_along_path(self, points, spacing=0.01, keep_last=True):
        """Order-preserving thinning: walk the ordered points and keep a point only
        when it is at least `spacing` (metres) away from the last kept point.
        Returns (kept_points, kept_indices); use the indices to subset pixels/colors."""
        if len(points) == 0:
            return points, np.array([], dtype=int)
        kept = [0]
        last = points[0]
        for i in range(1, len(points)):
            if np.linalg.norm(points[i] - last) >= spacing:
                kept.append(i)
                last = points[i]
        if keep_last and kept[-1] != len(points) - 1:
            kept.append(len(points) - 1)
        kept = np.asarray(kept)
        return points[kept], kept
    
    
    def _estimate_path_normals(self, surface_mask, depth_m, fx, fy, cx, cy, pix, radius=0.02, max_nn=30, z_max=np.inf):
        """Estimate normals on the whole object surface (not just the 1D path, where
        the plane fit would be degenerate) and look them up at the path pixels.
    
        surface_mask: bool (H, W) of the object (use the non-eroded mask so border
                      pixels still have neighbours on all sides).
        pix:          (N, 2) ordered path pixels (x, y).
        Returns (N, 3) normals in the same order as pix, facing the camera."""
        valid = surface_mask & (depth_m > 0) & (depth_m <= z_max)
        ys, xs = np.nonzero(valid)
        z = depth_m[ys, xs]
        surf = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    
        surf_pcd = o3d.geometry.PointCloud()
        surf_pcd.points = o3d.utility.Vector3dVector(surf)
        surf_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
        surf_pcd.orient_normals_towards_camera_location(np.zeros(3))
    
        normal_img = np.zeros((*depth_m.shape, 3))
        normal_img[ys, xs] = np.asarray(surf_pcd.normals)
        return normal_img[pix[:, 1], pix[:, 0]]
    
    
    def _build_pointcloud(self, points, colors=None):
        """Open3D cloud whose point order == row order of `points`."""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd


        
        
    def pixel_to_cloud(self, waypoints, image_color, image_depth, mask, depth_scale=1000.0, 
                       depth_trunc=10.0, mask_erode_px=0, normal_radius=None, interpolate=True, 
                       edge_win=None, edge_max_range=0.01, outlier_tol=None, outlier_window=7, 
                       outlier_mode="replace", max_step=None, RealEXtrinsic=False):
        
        """Outlier handling (all optional, None = off):
        edge_win: drop path pixels whose (2*edge_win+1)^2 depth neighbourhood has
            missing depth or a depth range > edge_max_range (border/background pixels) 
            (disabled if there's single coordinate).
        outlier_tol: running-median depth outlier threshold in metres (e.g. 0.01);
            outlier_mode "replace" (set depth to local median) or "drop".
        max_step: warn when consecutive final points are further apart than this (m).
        interpolate: True fills in all pixels between consecutive waypoints;
        False uses only the waypoints themselves (still mask-filtered, in order).
        spacing: minimum 3D distance (m) between consecutive output points,
        e.g. 0.01 for 1 cm. None disables downsampling.
        normal_radius: search radius (m) for normal estimation, e.g. 0.02. If set,
        normals are attached to the returned cloud (pcd.normals), in path order.
        None skips normals.
        mask can be: the SAM output dict, a (H, W) bool/int array, or an image path."""
    
        _, _, fx, fy, cx, cy, _, _ = self.get_cam_param(depth_to_color=RealEXtrinsic)
        
        depth_m = image_depth / depth_scale
        color = image_color / 255.0
        num_wp = len(waypoints)
        
        if num_wp==1: #check if single waypoint is valid and get closest one.
            waypoints = self._mask_kp_coord(waypoints[0], mask=mask, idx=0)
            
        mask_full = self._mask_from_sam(mask)  # Converts tensor to T/F mask
        
        mask = self._erode_mask(mask_full, mask_erode_px)   # used to shrink mask by number of pixels
        
        dense = self._densify_path(waypoints, interpolate=interpolate) # Interpolate to get detailed trajectory.
        inside = self._filter_by_mask(dense, mask)                     # Get only pixels that are inside mask.
        # print("inside: ", inside)
    
        if edge_win is not None and num_wp>1:                             # depth-edge pixels
            inside = inside[self._depth_edge_keep(inside, depth_m, edge_win, edge_max_range)]
            # print("edge_inside: ", inside)
    
        z = depth_m[inside[:, 1], inside[:, 0]]
        ok = (z > 0) & (z <= depth_trunc)                    # drop missing depth first
        inside, z = inside[ok], z[ok]
        # print("depth_inside: ", inside)
        
        if outlier_tol is not None and len(z) > 0:           # depth outliers
            z, keep = self._filter_depth_outliers(z, outlier_window, outlier_tol, outlier_mode)
            inside = inside[keep]
    
        points, pix = self._pixels_to_points(inside, depth_m, fx, fy, cx, cy, z_max=depth_trunc, z=z)
        n_valid = len(points)
    
        points, idx = self._downsample_along_path(points, spacing=self.spacing)
        pix = pix[idx]
    
        if max_step is not None:
            self._report_large_steps(points, max_step)
    
        colors = color[pix[:, 1], pix[:, 0]]
        pcd = self._build_pointcloud(points, colors)
    
        if normal_radius is not None:
            normals = self._estimate_path_normals(mask_full, depth_m, fx, fy, cx, cy, pix, radius=normal_radius, z_max=depth_trunc)
            pcd.normals = o3d.utility.Vector3dVector(normals)
            n_bad = int(np.sum(np.linalg.norm(normals, axis=1) < 0.5))
            if n_bad:
                print(f"warning: {n_bad} path points have no valid normal "
                      f"(too few neighbours); try a larger normal_radius")
    
        print(f"waypoints: {len(waypoints)} | densified: {len(dense)} | "
              f"in mask: {len(inside)} | valid depth: {n_valid} | "
              f"after spacing: {len(points)}")
        return pcd, points, pix, dense




class Inspector:
    def __init__(self, pcds, spacing, result_holder, say_func, camera_params_path='view.json'):
 
        if isinstance(pcds, np.ndarray):
            self.pcds = pcds.tolist()
        elif not isinstance(pcds, list):
            self.pcds = [pcds]
        else:
            self.pcds = pcds
            
        self.current_idx = 0
        self.pcd = self.pcds[self.current_idx]
        self.spacing = spacing
        self.say = say_func
        self.camera_params_path = camera_params_path
        self.camera_params = o3d.io.read_pinhole_camera_parameters(camera_params_path)
        #self.camera_params = o3d.io.read_pinhole_camera_parameters("VI_appdata/view.json")
        self.world_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=[0, 0, 0])
        self.result_holder = result_holder

        self.should_quit = [False]
        self.animate = [False]
        self.view_flag = True

        self.lock = threading.Lock()
        self.dirty = [False]


        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(window_name="Point Cloud Viewer", visible=True)
        self.ctr = self.vis.get_view_control()

        self.vis.add_geometry(self.world_mesh)
        self.vis.add_geometry(self.pcds[self.current_idx])
        
        self.vis.register_key_callback(ord("Q"), lambda vis: self.exit_viewer())
        self.vis.register_key_callback(ord("R"), lambda vis: self.rotate_object())
        self.vis.register_key_callback(ord("V"), lambda vis: self.reset_view())
        self.vis.register_key_callback(ord("T"), lambda vis: self.stop_rotation())
        self.vis.register_key_callback(ord("Z"), lambda vis: self.save_view_point())

        self.update_view()

    def save_view_point(self):
        self.say("Saving current viewpoint")
        self.camera_params = self.vis.get_view_control().convert_to_pinhole_camera_parameters()
        o3d.io.write_pinhole_camera_parameters(self.camera_params_path, self.camera_params)
    
    def update_view(self):
        with self.lock:
            self.vis.clear_geometries()
            self.vis.add_geometry(self.world_mesh)
            self.vis.add_geometry(self.pcds[self.current_idx])
            self.pcd = self.pcds[self.current_idx] #select new PCD
            self.ctr.convert_from_pinhole_camera_parameters(self.camera_params)
            self.dirty[0] = False
        
    def exit_viewer(self):
        self.say("Exiting viewer!")
        self.should_quit[0] = True
        print("Viewer quitting...")

    def rotate_object(self):
        self.say("rotating object!")
        self.animate[0] = not self.animate[0]
        print(f"Rotation animation: {'ON' if self.animate[0] else 'OFF'}")

    def reset_view(self):
        self.say("Resetting view!")
        self.ctr.convert_from_pinhole_camera_parameters(self.camera_params)
        print("View reset to default camera parameters.")

    def stop_rotation(self):
        self.say("Stopping rotation!")
        self.animate[0] = False
        print("Rotation animation stopped.")

    
    def preview_points_order(self, pcds, delay=0.05):
        
        if not isinstance(pcds, list):
                pcds = [pcds]
        
        points = np.asarray(pcds[0].points)
        num_points = len(points)
        
        highlight = o3d.geometry.TriangleMesh.create_sphere(radius=0.010)
        highlight.paint_uniform_color([0, 0, 1])
        highlight.translate(points[0])  # Start at first point
    
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="Highlight Points On Keypress")
        vis.add_geometry(self.world_mesh)
        for pcda in pcds:
            vis.add_geometry(pcda)
        vis.add_geometry(highlight)
        
        quit_flag = {"quit": False}
    
        def quit_callback(vis):
            quit_flag["quit"] = True
            print("Quitting...")
            return False
    
        # Press X to quit
        vis.register_key_callback(ord("X"), quit_callback)
        try:
            while not quit_flag["quit"]:
                for pcd in pcds:
                    if quit_flag["quit"]:
                            break
                    points = np.asarray(pcd.points)
                    num_points = len(points)
                    for idx in range(num_points):
                        if quit_flag["quit"]:
                            break
                        else:
                            pt = points[idx]
                            highlight.translate(pt, relative=False)
                            vis.update_geometry(highlight)
                            vis.poll_events()
                            vis.update_renderer()
                            time.sleep(delay)
        finally:
            vis.destroy_window()
            

    def run(self):
        try:
            while not self.should_quit[0]:
                self.vis.poll_events()
                self.vis.update_renderer()
                if self.animate[0]:
                    self.ctr.rotate(-2, 0)
                if self.dirty[0]:
                    self.update_view()
                time.sleep(0.001)
        finally:
            self.vis.destroy_window()


