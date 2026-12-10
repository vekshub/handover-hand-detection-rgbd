#!/usr/bin/env python3
"""
Standalone MobileSAM test: hand landmarks as point prompts for held-object seg.
Two-stage, v4:
  - Stage 1 (hand mask) unchanged.
  - Stage 2 prompts now sampled from the ring just OUTSIDE the hand mask
    (objects touch the hand; background usually doesn't) — much more reliable.
  - Bleeding guard removed (was killing legitimate masks).
Press 'q' to quit, 's' to save a snapshot.

Usage:
  python3 mobilesam_held_object_test_v4.py                      # laptop webcam (default)
  python3 mobilesam_held_object_test_v4.py --camera webcam --cam-index 1
  python3 mobilesam_held_object_test_v4.py --camera realsense   # RealSense D455
  python3 mobilesam_held_object_test_v4.py --device cpu         # force CPU
Device defaults to CUDA when available (then SAM runs on every frame).

Models (repo-root models/ folder):
  hand_landmarker.task  - included in the repo
  mobile_sam.pt         - not in git, download with:
    wget https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt -O models/mobile_sam.pt
"""
import argparse
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import torch
from mobile_sam import sam_model_registry, SamPredictor

# --------- Paths (repo-root models/ folder) ---------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")  # shared models/ at repo root
HAND_MODEL_PATH = os.path.join(MODELS_DIR, "hand_landmarker.task")
MOBILE_SAM_CKPT = os.path.join(MODELS_DIR, "mobile_sam.pt")
MOBILE_SAM_URL = ("https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/"
                  "master/weights/mobile_sam.pt")

# --------- Tunables ---------
RGB_W, RGB_H, RGB_FPS = 640, 480, 30
SEG_EVERY_N_FRAMES_CPU = 3   # SAM is ~1 s/frame on CPU, so skip frames
SEG_EVERY_N_FRAMES_GPU = 1   # on GPU, segment every frame
NUM_THREADS = 8

MASK_COLOR = (255, 0, 255)
HAND_MASK_COLOR = (0, 0, 255)
BBOX_COLOR = (255, 255, 0)

WRIST = 0
THUMB_TIP = 4
FINGER_TIPS = [8, 12, 16, 20]
PIP_JOINTS = [6, 10, 14, 18]
MCP_JOINTS = [5, 9, 13, 17]

NUM_OBJECT_PROMPTS = 5
RING_WIDTH = 18         # width of the "near hand" ring we sample from (px)
MIN_PROMPT_SPACING = 22 # min distance between selected prompts (px)


def hand_landmarks_to_px(landmarks, w, h):
    pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks])
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts.astype(np.int32)


def build_bbox(landmarks, w, h):
    """Tight-ish bbox: hand + grip direction + modest lateral."""
    def to_px(lm): return np.array([lm.x * w, lm.y * h])

    wrist = to_px(landmarks[WRIST])
    fingertips = np.array([to_px(landmarks[i]) for i in FINGER_TIPS])
    all_lms = np.array([to_px(landmarks[i]) for i in range(21)])

    ft_centroid = fingertips.mean(axis=0)
    direction = ft_centroid - wrist
    hand_size = np.linalg.norm(direction)
    if hand_size < 1:
        hand_size = 50
    dir_unit = direction / (hand_size + 1e-6)
    perp_unit = np.array([-dir_unit[1], dir_unit[0]])

    far = ft_centroid + dir_unit * hand_size * 1.4
    left = ft_centroid + perp_unit * hand_size * 0.7
    right = ft_centroid - perp_unit * hand_size * 0.7

    bbox_pts = np.vstack([all_lms, far, left, right])
    pad = hand_size * 0.10
    bbox = np.array([
        max(0, int(bbox_pts[:, 0].min() - pad)),
        max(0, int(bbox_pts[:, 1].min() - pad)),
        min(w - 1, int(bbox_pts[:, 0].max() + pad)),
        min(h - 1, int(bbox_pts[:, 1].max() + pad)),
    ])
    return bbox, ft_centroid, hand_size


def sample_object_prompts_from_ring(bbox, hand_mask, ft_centroid,
                                     n=NUM_OBJECT_PROMPTS):
    """Sample points from the RING just outside the hand mask, within bbox.
       This is where the held object lives — it touches the hand."""
    # Dilate hand by RING_WIDTH to get a ring just outside the hand
    k = RING_WIDTH * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(hand_mask.astype(np.uint8), kernel)
    ring = (dilated > 0) & (hand_mask == 0)

    # Restrict to bbox
    x0, y0, x1, y1 = bbox
    bbox_region = np.zeros_like(hand_mask, dtype=bool)
    bbox_region[y0:y1, x0:x1] = True
    ring &= bbox_region

    ys, xs = np.where(ring)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.int32)

    # Sort by distance to fingertip centroid — closest first
    d2 = (xs - ft_centroid[0]) ** 2 + (ys - ft_centroid[1]) ** 2
    order = np.argsort(d2)

    # Greedy pick with min spacing so prompts aren't clumped
    selected = []
    ms2 = MIN_PROMPT_SPACING ** 2
    for idx in order:
        x, y = int(xs[idx]), int(ys[idx])
        if all((x - sx) ** 2 + (y - sy) ** 2 > ms2 for sx, sy in selected):
            selected.append((x, y))
            if len(selected) >= n:
                break
    return np.array(selected, dtype=np.int32) if selected \
        else np.zeros((0, 2), dtype=np.int32)


def keep_component_near(mask, point):
    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    if n <= 2:
        return mask
    px = int(np.clip(point[0], 0, mask.shape[1] - 1))
    py = int(np.clip(point[1], 0, mask.shape[0] - 1))
    tgt = labels[py, px]
    if tgt > 0:
        return (labels == tgt).astype(np.uint8)
    best_lbl, best_d = -1, np.inf
    for l in range(1, n):
        ys, xs = np.where(labels == l)
        d = (xs.mean() - px) ** 2 + (ys.mean() - py) ** 2
        if d < best_d:
            best_d, best_lbl = d, l
    return (labels == best_lbl).astype(np.uint8) if best_lbl > 0 else mask


class WebcamSource:
    """Laptop / USB webcam via OpenCV."""
    def __init__(self, index, w, h, fps):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {index} "
                               f"(try --cam-index 1, check ls /dev/video*)")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self):
        ok, bgr = self.cap.read()
        return bgr if ok else None

    def stop(self):
        self.cap.release()


class RealSenseSource:
    """Intel RealSense (D455) colour stream."""
    def __init__(self, w, h, fps):
        import pyrealsense2 as rs  # imported lazily: not needed for webcam
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        self.pipe.start(cfg)

    def read(self):
        frames = self.pipe.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            return None
        return np.asanyarray(color.get_data()).copy()

    def stop(self):
        self.pipe.stop()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", choices=["webcam", "realsense"], default="webcam",
                    help="frame source (default: webcam)")
    ap.add_argument("--cam-index", type=int, default=0,
                    help="OpenCV webcam index (default: 0)")
    ap.add_argument("--hand-model", default=HAND_MODEL_PATH)
    ap.add_argument("--sam-ckpt", default=MOBILE_SAM_CKPT)
    ap.add_argument("--mirror", action="store_true",
                    help="flip webcam image horizontally (selfie view)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="where MobileSAM runs (default: cuda if available)")
    ap.add_argument("--seg-every", type=int, default=None,
                    help="run SAM every N frames (default: 1 on GPU, "
                         f"{SEG_EVERY_N_FRAMES_CPU} on CPU)")
    return ap.parse_args()


def resolve_device(choice):
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but torch.cuda.is_available() "
                         "is False (CPU-only torch build or NVIDIA driver problem).")
    return choice


def select_mask(masks, scores, pos_pts, neg_pts):
    best_idx, best_score = 0, -np.inf
    H, W = masks[0].shape
    for i, m in enumerate(masks):
        pos_in = sum(1 for p in pos_pts if m[p[1], p[0]] > 0) / max(len(pos_pts), 1)
        neg_in = sum(1 for p in neg_pts if m[p[1], p[0]] > 0) / max(len(neg_pts), 1)
        area_frac = m.sum() / (H * W)
        size_penalty = max(0, area_frac - 0.35) * 3.0
        custom = 2.0 * pos_in - 3.0 * neg_in + 0.5 * scores[i] - size_penalty
        if custom > best_score:
            best_score, best_idx = custom, i
    return best_idx


def main():
    args = parse_args()
    if not os.path.isfile(args.hand_model):
        raise SystemExit(f"Model not found: {args.hand_model}\n"
                         f"It should be in the repo under models/.")
    if not os.path.isfile(args.sam_ckpt):
        raise SystemExit(f"Model not found: {args.sam_ckpt}\n"
                         f"Download it with:\n"
                         f"  wget {MOBILE_SAM_URL} -O {args.sam_ckpt}")

    device = resolve_device(args.device)
    seg_every = args.seg_every or (
        SEG_EVERY_N_FRAMES_GPU if device == "cuda" else SEG_EVERY_N_FRAMES_CPU)
    gpu_name = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    print(f"Device: {device}{gpu_name}, SAM every {seg_every} frame(s)")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.hand_model),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    torch.set_num_threads(NUM_THREADS)
    print("Loading MobileSAM...")
    sam = sam_model_registry["vit_t"](checkpoint=args.sam_ckpt)
    sam.to(device).eval()
    predictor = SamPredictor(sam)
    print("Ready.")

    if args.camera == "realsense":
        source = RealSenseSource(RGB_W, RGB_H, RGB_FPS)
    else:
        source = WebcamSource(args.cam_index, RGB_W, RGB_H, RGB_FPS)
    print(f"Camera: {args.camera}")

    frame_idx = 0
    last_obj_mask = None
    last_hand_mask = None
    last_bbox = None
    last_sam_ms = 0.0
    last_score = 0.0
    last_obj_prompts = np.zeros((0, 2), dtype=np.int32)
    fps_buf = []

    try:
        while True:
            t0 = time.time()
            bgr = source.read()
            if bgr is None:
                continue
            if args.mirror:
                bgr = cv2.flip(bgr, 1)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = bgr.shape[:2]

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)
            hand_present = bool(result.hand_landmarks)

            if hand_present and frame_idx % seg_every == 0:
                lms = result.hand_landmarks[0]
                hand_pts = hand_landmarks_to_px(lms, w, h)
                bbox, ft_centroid, hand_size = build_bbox(lms, w, h)

                t_sam = time.time()
                predictor.set_image(rgb)

                # Stage 1
                hand_masks, _, _ = predictor.predict(
                    point_coords=hand_pts,
                    point_labels=np.ones(len(hand_pts)),
                    multimask_output=False,
                )
                hand_mask = hand_masks[0].astype(np.uint8)

                # Stage 2: prompts from ring around hand
                obj_pos = sample_object_prompts_from_ring(
                    bbox, hand_mask, ft_centroid)

                if len(obj_pos) > 0:
                    all_pts = np.vstack([obj_pos, hand_pts])
                    all_lbl = np.concatenate([
                        np.ones(len(obj_pos)),
                        np.zeros(len(hand_pts)),
                    ])
                    obj_masks, obj_scores, _ = predictor.predict(
                        point_coords=all_pts,
                        point_labels=all_lbl,
                        box=bbox,
                        multimask_output=True,
                    )
                    best = select_mask(obj_masks, obj_scores, obj_pos, hand_pts)
                    obj_mask = obj_masks[best].astype(np.uint8)
                    obj_mask = keep_component_near(obj_mask, obj_pos[0])
                    last_score = float(obj_scores[best])
                else:
                    obj_mask = np.zeros_like(hand_mask)
                    last_score = 0.0

                obj_mask[hand_mask > 0] = 0

                sam_ms = (time.time() - t_sam) * 1000
                last_obj_mask = obj_mask
                last_hand_mask = hand_mask
                last_bbox = bbox
                last_sam_ms = sam_ms
                last_obj_prompts = obj_pos

            # Visualization
            vis = bgr.copy()
            if last_hand_mask is not None:
                tint = vis.copy()
                tint[last_hand_mask > 0] = HAND_MASK_COLOR
                vis = cv2.addWeighted(tint, 0.30, vis, 0.70, 0)
            if last_obj_mask is not None:
                tint = vis.copy()
                tint[last_obj_mask > 0] = MASK_COLOR
                vis = cv2.addWeighted(tint, 0.55, vis, 0.45, 0)
            if last_bbox is not None:
                cv2.rectangle(vis,
                              (int(last_bbox[0]), int(last_bbox[1])),
                              (int(last_bbox[2]), int(last_bbox[3])),
                              BBOX_COLOR, 1)
            for p in last_obj_prompts:
                cv2.circle(vis, tuple(p), 6, (0, 255, 0), -1)
                cv2.circle(vis, tuple(p), 6, (0, 0, 0), 1)
            if hand_present:
                for lm in result.hand_landmarks[0]:
                    px = int(np.clip(lm.x * w, 0, w - 1))
                    py = int(np.clip(lm.y * h, 0, h - 1))
                    cv2.circle(vis, (px, py), 3, (255, 255, 255), -1)
                    cv2.circle(vis, (px, py), 3, (0, 0, 0), 1)

            dt = time.time() - t0
            fps_buf.append(1.0 / max(dt, 1e-3))
            if len(fps_buf) > 30:
                fps_buf.pop(0)
            fps = sum(fps_buf) / len(fps_buf)
            cv2.putText(
                vis,
                f"{fps:4.1f} FPS  SAM:{last_sam_ms:5.0f}ms  s:{last_score:.2f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
            )
            legend = "magenta=object  red=hand  green=ring prompts  white=landmarks"
            cv2.putText(vis, legend, (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            cv2.imshow("MobileSAM held-object test (v4)", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            if k == ord('s'):
                cv2.imwrite(f"snapshot_{frame_idx:05d}.png", vis)
            frame_idx += 1
    finally:
        source.stop()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
