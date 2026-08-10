#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Pose, TransformStamped
from tf2_ros import TransformBroadcaster

class CameraLiveTracker(Node):
    def __init__(self):
        super().__init__('camera_live_tracker', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        
        self.tf_broadcaster = TransformBroadcaster(self)
        self.camera_found = False
        
        # Fetch the camera pose from the topic we published in bridge
        self.subscription = self.create_subscription(Pose, '/model/external_camera/pose', self.pose_callback, 10)
            
        self.get_logger().info("Camera Live Tracker Started! Waiting for camera...")

    def pose_callback(self, msg):
        if not self.camera_found:
            self.get_logger().info("SUCCESS! Receiving dedicated camera pose. Aligning RViz...")
            self.camera_found = True

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'world'
        t.child_frame_id = 'camera_base_mount'
        
        t.transform.translation.x = msg.position.x
        t.transform.translation.y = msg.position.y
        t.transform.translation.z = msg.position.z
        t.transform.rotation = msg.orientation
        
        self.tf_broadcaster.sendTransform(t)

def main(args=None):
    rclpy.init(args=args)
    node = CameraLiveTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
