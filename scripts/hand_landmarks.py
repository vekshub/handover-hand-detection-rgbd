import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =========================
# SETUP HAND LANDMARKER
# =========================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode
HandLandmarkerResult = vision.HandLandmarkerResult

# Path to the hand landmark model (download from MediaPipe GitHub)
# Example: https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task
MODEL_PATH = "/home/vex/YOLO11n-pose-hands/mediapipe_test/hand_landmarker.task"

drawn_landmarks = []  # Global variable to store landmarks for drawing
drawn_world_landmarks = []  # Parallel list for world (meter) coordinates when available

# Finger tip ids and names (used for printing and overlay)
TIP_IDS = [4, 8, 12, 16, 20]
TIP_NAMES = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]

# =========================
# CALLBACK FUNCTION (live stream)
# =========================
def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    """Callback for LIVE_STREAM running mode.

    Stores detected image landmarks and world landmarks (if present) into
    global lists used by the main loop for drawing, and prints fingertip
    coordinates (image coords | world coords when available).
    """
    global drawn_landmarks, drawn_world_landmarks
    drawn_landmarks = []
    drawn_world_landmarks = []

    if result.hand_landmarks:
        world_landmarks_exist = hasattr(result, "hand_world_landmarks") and result.hand_world_landmarks is not None
        for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
            # Store all landmarks for drawing
            drawn_landmarks.append(hand_landmarks)
            # Store corresponding world landmarks or None
            if world_landmarks_exist and len(result.hand_world_landmarks) > hand_idx:
                drawn_world_landmarks.append(result.hand_world_landmarks[hand_idx])
            else:
                drawn_world_landmarks.append(None)

            # (Optional) Print fingertip coordinates
            print(f"\nHand {hand_idx+1}:")
            for tip_id, tip_name in zip(TIP_IDS, TIP_NAMES):
                lm = hand_landmarks[tip_id]
                img_coords = f"x={lm.x:.3f}, y={lm.y:.3f}, z={lm.z:.3f}"
                world_coords = ""
                if world_landmarks_exist and len(result.hand_world_landmarks) > hand_idx:
                    world_lms = result.hand_world_landmarks[hand_idx]
                    if len(world_lms) > tip_id:
                        wlm = world_lms[tip_id]
                        world_coords = f" | wx={wlm.x:.3f}, wy={wlm.y:.3f}, wz={wlm.z:.3f}"
                print(f"  {tip_name}: {img_coords}{world_coords}")

# =========================
# CREATE HAND LANDMARKER
# =========================
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result,
    num_hands=2,
)

landmarker = HandLandmarker.create_from_options(options)

# =========================
# INIT WEBCAM
# =========================
cap = cv2.VideoCapture(0)

# =========================
# MAIN LOOP
# =========================
frame_idx = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Send frame to hand landmarker
        landmarker.detect_async(mp_image, timestamp_ms=frame_idx * 33)  # ~30 FPS


        # Draw landmarks on the frame and overlay world coords for finger tips
        frame_h, frame_w = frame.shape[:2]
        for hand_idx, hand_landmarks in enumerate(drawn_landmarks):
            world_lms = None
            if hand_idx < len(drawn_world_landmarks):
                world_lms = drawn_world_landmarks[hand_idx]

            # compute geometric center (image coordinates) as the mean of all image landmarks
            if len(hand_landmarks) > 0:
                xs = [lm.x for lm in hand_landmarks]
                ys = [lm.y for lm in hand_landmarks]
                center_x = int(np.mean(xs) * frame_w)
                center_y = int(np.mean(ys) * frame_h)
                
            # draw all landmark points
            for lm in hand_landmarks:
                cx, cy = int(lm.x * frame_w), int(lm.y * frame_h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            # overlay world coords next to each fingertip (if available)
            for tip_id in TIP_IDS:
                if tip_id >= len(hand_landmarks):
                    continue
                lm = hand_landmarks[tip_id]
                cx, cy = int(lm.x * frame_w), int(lm.y * frame_h)
                if world_lms is not None and tip_id < len(world_lms):
                    wlm = world_lms[tip_id]
                    # compute Euclidean distance from origin (0,0,0) in meters
                    dist = np.linalg.norm([wlm.x, wlm.y, wlm.z])
                    text = f"{dist:.3f}m"
                    # draw black outline for readability
                    cv2.putText(frame, text, (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, text, (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Hand Tracking", frame)

        frame_idx += 1

        # Exit with ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

except KeyboardInterrupt:
    print("Exiting...")

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()
landmarker.close()