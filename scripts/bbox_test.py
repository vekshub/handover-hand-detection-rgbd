#!/usr/bin/python3
"""
ROS 2 hand-landmark node for Luxonis OAK-D Pro Wide.

Subscribes to:
  /oak/rgb/image_raw   (sensor_msgs/Image, bgr8)
  /oak/stereo/image_raw (sensor_msgs/Image, 16UC1 – mm)
  /oak/rgb/camera_info  (sensor_msgs/CameraInfo)

Maps MediaPipe 2-D hand landmarks → 3-D (metres) using the
aligned depth map and the RGB camera intrinsics.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
import threading

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

import mediapipe as mp
from mediapipe.tasks.python import vision


# ================= CONFIG =================
MODEL_PATH = "/home/vex/YOLO11n-pose-hands/mediapipe_test/hand_landmarker.task"

TIP_IDS = [4, 8, 12, 16, 20]
TIP_NAMES = ["thumb", "index", "middle", "ring", "pinky"]

DEPTH_PATCH = 7          # half-size of median patch around each landmark
DEPTH_MIN_MM = 100       # reject depth closer than 10 cm
DEPTH_MAX_MM = 10_000    # reject depth further than 10 m
DEPTH_OUTLIER_MM = 150   # reject pixels whose depth deviates >150 mm from patch median

# No-touch zone bounding box
BBOX_PAD_PX = 15         # pixel padding around the 2-D bounding box
BBOX_COLOUR = (0, 0, 255)  # red
BBOX_EXCLUDE = {0, 1}    # landmark indices to exclude (0=wrist, 1=thumb_cmc)

# MediaPipe hand skeleton edges (21 landmarks, 0-20)
# Hardcoded because mp.solutions.hands is absent in tasks-only builds.
CONN = frozenset({
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                   # palm base
})


# ================= MEDIAPIPE =================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode


# ================= HELPERS =================
def _put_outlined_text(img, text, org, scale, colour, thickness=1,
                       font=cv2.FONT_HERSHEY_SIMPLEX):
    """Draw text with a black outline for readability."""
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thickness + 2,
                cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, colour, thickness,
                cv2.LINE_AA)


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

        # -- MediaPipe hand landmarker (LIVE_STREAM) ---------------------
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.LIVE_STREAM,
            result_callback=self._mp_callback,
            num_hands=2,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._frame_ts = 0             # strictly increasing timestamp for MP

        # -- Timer drives the display loop at ~30 Hz --------------------
        self.create_timer(1.0 / 30.0, self._update)

        self.get_logger().info("HandNode ready – waiting for camera topics …")

    # ------------------------------------------------------------------ #
    #  Subscriber callbacks (run in executor threads)                      #
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    #  MediaPipe async result callback                                     #
    # ------------------------------------------------------------------ #
    def _mp_callback(self, result, output_image, timestamp_ms):
        with self._lock:
            self._landmarks = (
                result.hand_landmarks if result.hand_landmarks else [])
            self._world_landmarks = (
                result.hand_world_landmarks
                if result.hand_world_landmarks else [])

    # ------------------------------------------------------------------ #
    #  Depth helpers                                                       #
    # ------------------------------------------------------------------ #
    def _get_depth_mm(self, depth_map, u, v):
        """
        Return robust depth (mm) at pixel (u, v).

        Two-pass approach:
          1. Take a (2*DEPTH_PATCH+1)² patch, keep values in [MIN, MAX].
          2. Compute a first-pass median.
          3. Reject pixels that deviate from that median by >DEPTH_OUTLIER_MM
             (kills background bleed-through at finger edges).
          4. Return the second-pass median of the survivors.
        """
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

    def _compute_hand_bbox_2d(self, hand, w, h):
        """
        Compute a 2-D bounding box around hand landmarks,
        excluding indices in BBOX_EXCLUDE (wrist + thumb_cmc).

        Returns (x0, y0, x1, y1) in pixel coords or None.
        """
        xs, ys = [], []
        for idx, lm in enumerate(hand):
            if idx in BBOX_EXCLUDE:
                continue
            xs.append(int(lm.x * w))
            ys.append(int(lm.y * h))

        if len(xs) < 4:
            return None

        pad = BBOX_PAD_PX
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(w - 1, max(xs) + pad)
        y1 = min(h - 1, max(ys) + pad)
        return (x0, y0, x1, y1)

    def _draw_2d_bbox(self, frame, rect, depth_map):
        """Draw a 2-D rectangle and label it with the centre depth."""
        x0, y0, x1, y1 = rect
        cv2.rectangle(frame, (x0, y0), (x1, y1), BBOX_COLOUR, 2)

        # sample depth at the rectangle centre
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        Z_mm = self._get_depth_mm(depth_map, cx, cy)
        if not np.isnan(Z_mm):
            _put_outlined_text(
                frame,
                f"NO-TOUCH  {Z_mm / 1000:.2f}m",
                (x0, y0 - 8), 0.45, BBOX_COLOUR)

    # ------------------------------------------------------------------ #
    #  Timer-driven display loop                                           #
    # ------------------------------------------------------------------ #
    def _update(self):
        # ---- grab latest frames under lock ----------------------------
        with self._lock:
            if self._rgb is None or self._depth is None:
                return
            frame = self._rgb.copy()
            depth = self._depth.copy()
            new_rgb = self._rgb_new
            self._rgb_new = False

        h, w = frame.shape[:2]

        # ---- run MediaPipe only when a fresh RGB arrived ---------------
        if new_rgb:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=rgb)
                self._landmarker.detect_async(mp_image, self._frame_ts)
                self._frame_ts += 1
            except Exception as e:
                self.get_logger().warn(f"MediaPipe error: {e}")

        # ---- snapshot current landmarks --------------------------------
        with self._lock:
            hands = list(self._landmarks)

        # ---- draw ------------------------------------------------------
        for hand in hands:
            pts = {}
            for idx, lm in enumerate(hand):
                px, py = int(lm.x * w), int(lm.y * h)
                pts[idx] = (px, py)
                cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

            # skeleton
            for (a, b) in CONN:
                if a in pts and b in pts:
                    cv2.line(frame, pts[a], pts[b], (0, 255, 0), 1,
                             cv2.LINE_AA)

            # fingertip XYZ
            # First, get the wrist depth as an anchor – all fingertips
            # on the same hand should be within ~400 mm of the wrist.
            wrist_lm = hand[0]
            wrist_u = int(wrist_lm.x * w)
            wrist_v = int(wrist_lm.y * h)
            wrist_Z = self._get_depth_mm(depth, wrist_u, wrist_v)
            MAX_FINGER_OFFSET_MM = 400  # max plausible finger-to-wrist depth

            for tip_id, name in zip(TIP_IDS, TIP_NAMES):
                if tip_id >= len(hand):
                    continue
                lm = hand[tip_id]
                px, py = int(lm.x * w), int(lm.y * h)

                Z_mm = self._get_depth_mm(depth, px, py)

                # Sanity: if wrist depth is valid, reject fingertip depths
                # that are implausibly far from the wrist (edge artefact).
                if not np.isnan(wrist_Z) and not np.isnan(Z_mm):
                    if abs(Z_mm - wrist_Z) > MAX_FINGER_OFFSET_MM:
                        Z_mm = np.nan   # discard this reading

                X, Y, Z = self._pixel_to_3d(px, py, Z_mm)

                if not np.isnan(Z):
                    _put_outlined_text(
                        frame, f"{Z:.2f}m",
                        (px + 5, py - 5), 0.40, (0, 255, 255))
                    _put_outlined_text(
                        frame,
                        f"({X:.2f}, {Y:.2f}, {Z:.2f})",
                        (px + 5, py + 15), 0.30, (200, 200, 255))

            # ---- 2-D bounding box (no-touch zone) -----------------------
            rect = self._compute_hand_bbox_2d(hand, w, h)
            if rect is not None:
                self._draw_2d_bbox(frame, rect, depth)

        cv2.imshow("Hand ROS2 + Depth", frame)
        key = cv2.waitKey(1)
        if key == 27:  # ESC
            self.get_logger().info("ESC pressed – shutting down")
            rclpy.try_shutdown()

    # ------------------------------------------------------------------ #
    #  Clean-up                                                            #
    # ------------------------------------------------------------------ #
    def destroy_node(self):
        self._landmarker.close()
        cv2.destroyAllWindows()
        super().destroy_node()


# ================= MAIN =================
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