# handover-hand-detection-rgbd

ROS 2 node that detects hands in real time using a **Luxonis OAK-D** camera, maps 2D MediaPipe landmarks to 3D using the aligned stereo depth map, and draws a 3D bounding box around the hand.

---

## Directory Structure

```
handover-hand-detection-rgbd/
├── models/
│   ├── hand_landmarker.task     # MediaPipe hand landmark model (downloaded separately)
│   └── mobile_sam.pt            # MobileSAM weights (not in git, see held_object/QUICKSTART.md)
├── held_object/                 # Held-object segmentation (MediaPipe + MobileSAM)
└── scripts/
    └── run_detection.py         
```

### `models/`
Contains the MediaPipe hand landmarker model file for detecting 21 hand landmarks:  [MediaPipe Hand Landmarker model](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

### `scripts/`
Contains the single entry-point ROS 2 node `run_detection.py`. It subscribes to the OAK-D camera topics, runs MediaPipe inference on the RGB stream, back-projects each hand landmark to 3D using the depth map and camera intrinsics, and renders the result in an OpenCV window.

### `held_object/`
Standalone held-object segmentation test: MediaPipe hand landmarks are used as point prompts for MobileSAM to segment the hand and the object it holds. Runs on CPU with a laptop webcam (default) or a RealSense camera (`--camera realsense`). See [`held_object/QUICKSTART.md`](held_object/QUICKSTART.md).

---

## ROS 2 Topics

### Subscribed

| Topic | Type | Description |
|---|---|---|
| `/oak/rgb/image_raw` | `sensor_msgs/Image` | RGB camera stream used for inference |
| `/oak/stereo/image_raw` | `sensor_msgs/Image` | 16-bit depth map in mm |
| `/oak/rgb/camera_info` | `sensor_msgs/CameraInfo` | Camera intrinsics (fx, fy, cx, cy) |

### Published

| Topic | Type | Description |
|---|---|---|
| `/hand_detection/bounding_box_3d` | `vision_msgs/BoundingBox3DArray` | Smoothed 3D bounding box around the detected hand, published at 10 Hz in the `oak_rgb_camera_optical_frame`. Contains one box when a hand is detected, empty array otherwise. |

---

## How to Run

Make sure your ROS 2 environment is sourced and the OAK-D driver is publishing on the topics above, then:

```bash
cd handover-hand-detection-rgbd/scripts
python3 run_detection.py
```

Press **ESC** in the OpenCV window to shut down.

---

## Configuration

All tunable parameters are defined at the top of `run_detection.py`.

### Overlay Toggles

| Parameter | Default | Description |
|---|---|---|
| `SHOW_LANDMARKS` | `True` | Draw detected landmarks as green circles |
| `SHOW_SKELETON` | `True` | Draw skeleton connections between landmarks |
| `SHOW_DEPTH_TEXT` | `True` | Show depth (in metres) next to each fingertip |
| `SHOW_3D_COORDINATES` | `False` | Show full (X, Y, Z) coordinates next to each fingertip |
| `SHOW_BOUNDING_BOX` | `True` | Draw the 3D bounding box around the hand |

### Depth Extraction

| Parameter | Default | Description |
|---|---|---|
| `DEPTH_PATCH` | `7` | Half-size of the pixel patch sampled around each landmark for the median filter. A value of 7 means a 15×15 pixel area is used. |
| `DEPTH_MIN_MM` | `100` | Minimum valid depth in mm. Readings below this (closer than 10 cm) are rejected as hardware noise. |
| `DEPTH_MAX_MM` | `6000` | Maximum valid depth in mm. Matches the OAK-D Pro's rated range. |
| `DEPTH_OUTLIER_MM` | `50` | In the second pass of the median filter, pixels that deviate more than this value from the first-pass median are rejected. Prevents background edge-bleed from polluting a landmark's depth. |

### 3D Bounding Box

| Parameter | Default | Description |
|---|---|---|
| `BBOX_PAD_M` | `0.005` | Padding added to all sides of the bounding box in metres (5 mm). |
| `BBOX_COLOUR` | `(0, 0, 255)` | Wireframe colour in BGR. Default is red. |
| `BBOX_EXCLUDE` | `{0}` | Set of landmark indices excluded from the bounding box calculation. Index 0 is the wrist, excluded because it sits at the edge of the frame and often gets noisy depth readings. |
| `BBOX_MIN_PTS` | `8` | Minimum number of valid 3D landmarks required before a bounding box is drawn. Prevents a box from being drawn when tracking is unreliable. |
| `BBOX_MAX_Z_EXTENT` | `0.12` | Maximum depth thickness of the box in metres (12 cm). If depth noise stretches the box further than this, it is clamped and centred on the median hand depth. |
| `BBOX_MIN_Z_EXTENT` | `0.05` | Minimum depth thickness of the box in metres (5 cm). Prevents the box from collapsing flat when the hand is perfectly parallel to the camera. |
| `BBOX_Z_OUTLIER_M` | `0.15` | After all landmarks are back-projected to 3D, any point whose Z deviates more than this from the cloud median is discarded. This is the primary defence against rogue landmarks that slipped through the local depth filter and landed on the background. |

### Publisher

| Parameter | Default | Description |
|---|---|---|
| `SMOOTH_BUFFER_SIZE` | `6` | Number of recent frames to average when computing the published bounding box. At ~30 Hz input this equals ~0.2 seconds of smoothing, giving the robot a stable target. |
| `PUBLISH_HZ` | `10` | Rate at which the smoothed bounding box is published. |
| `BBOX_FRAME_ID` | `oak_rgb_camera_optical_frame` | TF frame the published bounding box coordinates are expressed in. |
