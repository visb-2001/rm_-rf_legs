import rclpy
from rclpy.node import Node
from brain_client.skill_types import Skill
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
# Note: You will also need imports for tf2_ros and sensor_msgs/Image for the depth mapping

class MoveToDetectedObject(Skill):
    def __init__(self, ros_node: Node):
        super().__init__()
        self.node = ros_node
        # Initialize Nav2 Action Client
        self.nav_client = ActionClient(self.node, NavigateToPose, 'navigate_to_pose')

    @property
    def name(self) -> str:
        return "move_to_detected_object"

    @property
    def description(self) -> str:
        return "Navigates the robot to an object based on its X, Y pixel coordinates from the camera."

    def execute(self, x_pixel: int, y_pixel: int):
        # 1. DEPROJECTION
        # Subscribe to or fetch the latest depth frame from the stereo camera.
        # depth_value = get_depth_at_pixel(x_pixel, y_pixel)
        # target_3d_camera_frame = deproject_pixel_to_3d(x_pixel, y_pixel, depth_value, intrinsics)
        
        # 2. TF2 TRANSFORMATION
        # Use tf2_ros.Buffer and tf2_ros.TransformListener to transform target_3d_camera_frame
        # into target_3d_map_frame (the global map coordinates).
        # target_pose = transform_to_map_frame(target_3d_camera_frame)

        # 3. NAV2 PATH PLANNING
        target_pose_msg = PoseStamped()
        target_pose_msg.header.frame_id = 'map'
        target_pose_msg.header.stamp = self.node.get_clock().now().to_msg()
        # Set your transformed X, Y coordinates
        # target_pose_msg.pose.position.x = target_pose.x
        # target_pose_msg.pose.position.y = target_pose.y
        # target_pose_msg.pose.orientation.w = 1.0 # Or calculate facing angle
        
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = target_pose_msg

        self.nav_client.wait_for_server()
        
        # Send the goal asynchronously
        future = self.nav_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self.node, future)
        
        # Optionally wait for the navigation result to yield success/failure back to BASIC
        return "Successfully navigated to the detected object."
