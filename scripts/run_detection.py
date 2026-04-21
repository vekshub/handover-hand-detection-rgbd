#!/usr/bin/python3
"""
ROS 2 hand-landmark node for Luxonis OAK-D.
Maps MediaPipe 2D hand landmarks to 3D using the aligned depth map and RGB camera intrinsics.
"""

import threading
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from mediapipe.tasks.python import vision
from vision_msgs.msg import BoundingBox3D, BoundingBox3DArray
from geometry_msgs.msg import Pose, Point, Quaternion, Vector3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = str(PROJECT_ROOT / "models" / "hand_landmarker.task")

TIP_IDS = [4, 8, 12, 16, 20]
TIP_NAMES = ["thumb", "index", "middle", "ring", "pinky"]

# Overlay toggles
SHOW_LANDMARKS = True # draw detected landmarks as green circles
SHOW_SKELETON = True # draw skeleton connections between landmarks
SHOW_DEPTH_TEXT = True # display depth values near landmarks
SHOW_3D_COORDINATES = False # display 3D coordinates near landmarks
SHOW_BOUNDING_BOX = True # draw 3D bounding box around hand

# Depth extraction params
DEPTH_PATCH = 7 # pixels around the landmark to consider for median filtering
DEPTH_MIN_MM = 100 # minimum valid depth in millimeters
DEPTH_MAX_MM = 6_000 # maximum valid depth in millimeters
DEPTH_OUTLIER_MM = 50 # depth outlier threshold in millimeters

# 3D Bounding box params
BBOX_PAD_M = 0.005 # padding around the bounding box in meters
BBOX_COLOUR = (0, 0, 255) # bounding box color (BGR)
BBOX_EXCLUDE = {0} # landmarks to exclude from bounding box (0 = wrist)
BBOX_MIN_PTS = 8 # minimum number of valid 3D points required to draw a bounding box
BBOX_MAX_Z_EXTENT = 0.12 # maximum depth size of the box (12cm) to avoid blow-up
BBOX_MIN_Z_EXTENT = 0.05 # minimum depth size of the box (5cm) to avoid flattening
BBOX_Z_OUTLIER_M = 0.15  # reject any landmark whose Z deviates more than this from the cloud median

# Publisher params
SMOOTH_BUFFER_SIZE = 6  # number of frames to average (at ~30Hz, 6 = ~0.2s of smoothing)
PUBLISH_HZ = 10         # rate at which the smoothed bbox is published
BBOX_FRAME_ID = "oak_rgb_camera_optical_frame"

# MediaPipe hand landmarks indexes from the docs 
CONN = frozenset({
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                   # palm base
})

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

def _put_outlined_text(img, text, org, scale, colour, thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, colour, thickness, cv2.LINE_AA)


class HandNode(Node):
    def __init__(self):
        super().__init__("hand_node")

        self._bridge = CvBridge()

        # latest frames (written by subscriber threads)
        self._rgb = None
        self._depth = None
        self._rgb_new = False          # flag: fresh rgb has arrived

        # intrinsics (set once from CameraInfo)
        self._fx = self._fy = self._cx = self._cy = None

        # lock guards _rgb, _depth, _rgb_new, landmarks, world_landmarks
        self._lock = threading.Lock()

        # mediapipe results (written by async callback)
        self._landmarks = []
        self._world_landmarks = []

        # rolling buffer of (centre, size) tuples for bbox smoothing
        self._bbox_buffer = deque(maxlen=SMOOTH_BUFFER_SIZE)

        # -- QoS: match the OAK-D ROS driver (RELIABLE, keep-last 1) ----
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(
            Image, "/oak/rgb/image_raw", self._rgb_cb, sensor_qos)
        self.create_subscription(
            Image, "/oak/stereo/image_raw", self._depth_cb, sensor_qos)
        self.create_subscription(
            CameraInfo, "/oak/rgb/camera_info", self._info_cb, 10)

        self._bbox_pub = self.create_publisher(
            BoundingBox3DArray, "/hand_detection/bounding_box_3d", 10)

        # -- MediaPipe hand landmarker (LIVE_STREAM) ---------------------
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.LIVE_STREAM,
            result_callback=self._mp_callback,
            num_hands=1,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._frame_ts = 0             # strictly increasing timestamp for MP

        self.create_timer(1.0 / 30.0, self._update)
        self.create_timer(1.0 / PUBLISH_HZ, self._publish_bbox)

        self.get_logger().info("HandNode ready - waiting for camera topics...")

    def _rgb_cb(self, msg: Image):
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().warn(f"RGB conversion error: {e}")
            return
        with self._lock:
            self._rgb = frame
            self._rgb_new = True

    def _depth_cb(self, msg: Image):
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, "passthrough")
        except Exception as e:
            self.get_logger().warn(f"Depth conversion error: {e}")
            return
        with self._lock:
            self._depth = frame

    def _info_cb(self, msg: CameraInfo):
        if self._fx is not None:
            return                     # already set
        self._fx = msg.k[0]
        self._fy = msg.k[4]
        self._cx = msg.k[2]
        self._cy = msg.k[5]
        self.get_logger().info(
            f"Intrinsics  fx={self._fx:.1f}  fy={self._fy:.1f}  "
            f"cx={self._cx:.1f}  cy={self._cy:.1f}")

    def _mp_callback(self, result, output_image, timestamp_ms):
        with self._lock:
            self._landmarks = (
                result.hand_landmarks if result.hand_landmarks else [])
            self._world_landmarks = (
                result.hand_world_landmarks
                if result.hand_world_landmarks else [])

    def _get_depth_mm(self, depth_map, u, v):
        """Get depth using a 2-pass median filter to reject edge noise."""
        h, w = depth_map.shape[:2]
        u = int(np.clip(u, 0, w - 1))
        v = int(np.clip(v, 0, h - 1))

        y0 = max(0, v - DEPTH_PATCH)
        y1 = min(h, v + DEPTH_PATCH + 1)
        x0 = max(0, u - DEPTH_PATCH)
        x1 = min(w, u + DEPTH_PATCH + 1)

        roi = depth_map[y0:y1, x0:x1].astype(np.float32)

        # pass 1 – basic range gate
        valid = roi[(roi > DEPTH_MIN_MM) & (roi < DEPTH_MAX_MM)]
        if len(valid) == 0:
            return np.nan

        med1 = float(np.median(valid))

        # pass 2 – reject outliers far from the first median
        inliers = valid[np.abs(valid - med1) < DEPTH_OUTLIER_MM]
        if len(inliers) == 0:
            return med1                # fall back to first pass

        return float(np.median(inliers))

    def _pixel_to_3d(self, u, v, Z_mm):
        """Back-project pixel (u,v) + depth Z (mm) → (X, Y, Z) in metres."""
        if self._fx is None or np.isnan(Z_mm):
            return (np.nan, np.nan, np.nan)
        X = (u - self._cx) * Z_mm / self._fx
        Y = (v - self._cy) * Z_mm / self._fy
        return X / 1000.0, Y / 1000.0, Z_mm / 1000.0

    def _project_3d_to_pixel(self, X_m, Y_m, Z_m):
        """Project a 3-D point (metres) back to pixel coordinates."""
        if Z_m <= 0 or self._fx is None:
            return None
        X_mm, Y_mm, Z_mm = X_m * 1000, Y_m * 1000, Z_m * 1000
        u = int(self._fx * X_mm / Z_mm + self._cx)
        v = int(self._fy * Y_mm / Z_mm + self._cy)
        return (u, v)

    def _compute_hand_aabb(self, hand, depth_map, w, h):
        pts = []
        for idx, lm in enumerate(hand):
            if idx in BBOX_EXCLUDE:
                continue
            px, py = int(lm.x * w), int(lm.y * h)
            Z_mm = self._get_depth_mm(depth_map, px, py)
            if np.isnan(Z_mm):
                continue
            X, Y, Z = self._pixel_to_3d(px, py, Z_mm)
            if not np.isnan(Z):
                pts.append((X, Y, Z))

        if len(pts) < BBOX_MIN_PTS:
            return None

        arr = np.array(pts)

        # Reject 3D points whose Z is far from the cloud median.
        # This catches landmarks that slipped through the local depth filter
        # but landed on background pixels with completely wrong depth values.
        cloud_med_z = np.median(arr[:, 2])
        arr = arr[np.abs(arr[:, 2] - cloud_med_z) < BBOX_Z_OUTLIER_M]

        if len(arr) < BBOX_MIN_PTS:
            return None

        mn = arr.min(axis=0) - BBOX_PAD_M
        mx = arr.max(axis=0) + BBOX_PAD_M

        z_extent = mx[2] - mn[2]
        med_z = np.median(arr[:, 2])

        if z_extent > BBOX_MAX_Z_EXTENT:
            half_z = BBOX_MAX_Z_EXTENT / 2.0
            mn[2] = med_z - half_z
            mx[2] = med_z + half_z
        elif z_extent < BBOX_MIN_Z_EXTENT:
            half_z = BBOX_MIN_Z_EXTENT / 2.0
            mn[2] = med_z - half_z
            mx[2] = med_z + half_z

        centre = (mn + mx) / 2.0
        size   = mx - mn
        with self._lock:
            self._bbox_buffer.append((centre.copy(), size.copy()))

        return {'min': tuple(mn), 'max': tuple(mx),
                'centre': tuple((mn + mx) / 2),
                'size': tuple(mx - mn)}

    def _publish_bbox(self):
        arr_msg = BoundingBox3DArray()
        arr_msg.header.stamp = self.get_clock().now().to_msg()
        arr_msg.header.frame_id = BBOX_FRAME_ID

        with self._lock:
            buffer = list(self._bbox_buffer)

        if buffer:
            centres = np.array([c for c, _ in buffer])
            sizes   = np.array([s for _, s in buffer])
            avg_c = centres.mean(axis=0)
            avg_s = sizes.mean(axis=0)

            box = BoundingBox3D()
            box.center = Pose(
                position=Point(x=float(avg_c[0]), y=float(avg_c[1]), z=float(avg_c[2])),
                orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
            )
            box.size = Vector3(x=float(avg_s[0]), y=float(avg_s[1]), z=float(avg_s[2]))
            arr_msg.boxes.append(box)

        self._bbox_pub.publish(arr_msg)

    def _draw_3d_bbox(self, frame, bbox):
        x0, y0, z0 = bbox['min']
        x1, y1, z1 = bbox['max']

        # 8 corners in 3D
        corners_3d = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]

        corners_2d = []
        for pt in corners_3d:
            p = self._project_3d_to_pixel(*pt)
            if p is None:
                return                 # a corner is behind the camera
            corners_2d.append(p)

        # 12 edges
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),   # near face
            (4, 5), (5, 6), (6, 7), (7, 4),   # far face
            (0, 4), (1, 5), (2, 6), (3, 7),   # near ↔ far
        ]

        # draw far face slightly thinner so depth is perceivable
        for (a, b) in edges:
            thick = 1 if (a >= 4 and b >= 4) else 2
            cv2.line(frame, corners_2d[a], corners_2d[b],
                     BBOX_COLOUR, thick, cv2.LINE_AA)

    def _update(self):
        # snapshot frames under lock
        with self._lock:
            if self._rgb is None or self._depth is None:
                return
            frame = self._rgb.copy()
            depth = self._depth.copy()
            new_rgb = self._rgb_new
            self._rgb_new = False

        h, w = frame.shape[:2]

        # pass image to mediapipe inference
        if new_rgb:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=rgb)
                self._landmarker.detect_async(mp_image, self._frame_ts)
                self._frame_ts += 1
            except Exception as e:
                self.get_logger().warn(f"MediaPipe error: {e}")

        with self._lock:
            hands = list(self._landmarks)

        for hand in hands:
            pts = {}
            for idx, lm in enumerate(hand):
                px, py = int(lm.x * w), int(lm.y * h)
                pts[idx] = (px, py)
                if SHOW_LANDMARKS:
                    cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

            # skeleton
            if SHOW_SKELETON:
                for (a, b) in CONN:
                    if a in pts and b in pts:
                        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 1, cv2.LINE_AA)

            # Draw labels and fetch depth for fingertips
            for tip_id, name in zip(TIP_IDS, TIP_NAMES):
                if tip_id >= len(hand):
                    continue
                lm = hand[tip_id]
                px, py = int(lm.x * w), int(lm.y * h)

                Z_mm = self._get_depth_mm(depth, px, py)

                X, Y, Z = self._pixel_to_3d(px, py, Z_mm)

                if not np.isnan(Z):
                    if SHOW_DEPTH_TEXT:
                        _put_outlined_text(
                            frame, f"{Z:.2f}m",
                            (px + 5, py - 5), 0.40, (0, 255, 255))
                    if SHOW_3D_COORDINATES:
                        _put_outlined_text(
                            frame,
                            f"({X:.2f}, {Y:.2f}, {Z:.2f})",
                            (px + 5, py + 15), 0.30, (200, 200, 255))

            # 3D bounding box logic
            if SHOW_BOUNDING_BOX:
                aabb = self._compute_hand_aabb(hand, depth, w, h)
                if aabb is not None:
                    self._draw_3d_bbox(frame, aabb)

        cv2.imshow("Hand ROS2 + Depth", frame)
        key = cv2.waitKey(1)
        if key == 27:  # ESC
            self.get_logger().info("ESC pressed - shutting down")
            rclpy.try_shutdown()

    def destroy_node(self):
        self._landmarker.close()
        cv2.destroyAllWindows()
        super().destroy_node()

def main():
    rclpy.init()
    node = HandNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()