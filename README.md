# handover-hand-detection-rgbd

ROS 2 node that detects hands in real time using a **Luxonis OAK-D** camera, maps 2D MediaPipe landmarks to 3D using the aligned stereo depth map, and draws a 3D bounding box around the hand.

---

## Directory Structure

```
handover-hand-detection-rgbd/
├── models/
│   └── hand_landmarker.task     # MediaPipe hand landmark model (downloaded separately)
└── scripts/
    └── run_detection.py         
```

### `models/`
Contains the MediaPipe hand landmarker model file for detecting 21 hand landmarks:  [MediaPipe Hand Landmarker model](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

### `scripts/`
Contains the single entry-point ROS 2 node `run_detection.py`. It subscribes to the OAK-D camera topics, runs MediaPipe inference on the RGB stream, back-projects each hand landmark to 3D using the depth map and camera intrinsics, and renders the result in an OpenCV window.

---

## ROS 2 Topics

| Topic | Type | Description |
|---|---|---|
| `/oak/rgb/image_raw` | `sensor_msgs/Image` | RGB camera stream used for inference |
| `/oak/stereo/image_raw` | `sensor_msgs/Image` | 16-bit depth map in mm |
| `/oak/rgb/camera_info` | `sensor_msgs/CameraInfo` | Camera intrinsics (fx, fy, cx, cy) |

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
