#!/usr/bin/env python3
"""
HeldObjectSegmenter: two-stage segmentation of an object held in a human hand.

Stage 1: segment the hand from all 21 MediaPipe landmarks (positive prompts).
Stage 2: sample positive prompts from the ring just outside the hand mask
         (objects touch the hand, background usually doesn't), then segment the
         object with the hand landmarks acting as negative prompts.

This class is deliberately backend-agnostic. To swap to SAM 2 / NanoSAM /
EfficientSAM on GPU later, write a sibling class with the same public methods
(__init__, set_image, predict) and change the import in the ROS node — nothing
else has to change.

Public API:
    seg = HeldObjectSegmenter(model_checkpoint, device='cpu', num_threads=8)
    seg.set_image(rgb_uint8_HxWx3)        # once per frame
    out = seg.predict(hand_landmarks)     # MediaPipe NormalizedLandmark list (len 21)
    # out['object_mask'], out['hand_mask']:  HxW uint8 binary masks
    # out['bbox']: np.array([x0,y0,x1,y1])
    # out['score']: float (SAM confidence for object mask)
    # out['object_prompts']: Nx2 int (positive prompts used in stage 2, for debug)
"""
import cv2
import numpy as np
import torch
from mobile_sam import sam_model_registry, SamPredictor

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
FINGER_TIPS = [8, 12, 16, 20]


class HeldObjectSegmenter:
    # ---- Tunables (matched to v4 standalone test) ----
    NUM_OBJECT_PROMPTS = 5
    RING_WIDTH = 18          # px width of "near hand" sampling ring
    MIN_PROMPT_SPACING = 22  # px between selected prompts
    HAND_LATERAL = 0.7       # bbox lateral extent as fraction of hand_size
    HAND_FAR = 1.4           # bbox extent along grip direction
    HAND_PAD = 0.10          # extra bbox padding as fraction of hand_size

    def __init__(self, model_checkpoint, device="cpu", num_threads=8):
        self.device = device
        if device == "cpu":
            torch.set_num_threads(num_threads)
        sam = sam_model_registry["vit_t"](checkpoint=model_checkpoint)
        sam.to(device).eval()
        self._predictor = SamPredictor(sam)
        self._image_set = False
        self._image_shape = None  # (H, W)

    # --------------------------- Public API ---------------------------

    def set_image(self, rgb):
        """Cache image embedding. Call once per frame before predict()."""
        self._predictor.set_image(rgb)
        self._image_set = True
        self._image_shape = rgb.shape[:2]

    def predict(self, hand_landmarks):
        """Run two-stage segmentation. hand_landmarks: iterable of objects with .x .y."""
        if not self._image_set:
            raise RuntimeError("Call set_image() before predict().")
        h, w = self._image_shape

        hand_pts = self._landmarks_to_px(hand_landmarks, w, h)
        bbox, ft_centroid, _ = self._build_bbox(hand_landmarks, w, h)

        # Stage 1: hand mask
        hand_masks, _, _ = self._predictor.predict(
            point_coords=hand_pts,
            point_labels=np.ones(len(hand_pts)),
            multimask_output=False,
        )
        hand_mask = hand_masks[0].astype(np.uint8)

        # Stage 2: object prompts from ring around the hand
        obj_pos = self._sample_ring(bbox, hand_mask, ft_centroid)

        if len(obj_pos) == 0:
            return {
                "object_mask": np.zeros((h, w), dtype=np.uint8),
                "hand_mask": hand_mask,
                "bbox": bbox,
                "score": 0.0,
                "object_prompts": obj_pos,
            }

        all_pts = np.vstack([obj_pos, hand_pts])
        all_lbl = np.concatenate([np.ones(len(obj_pos)), np.zeros(len(hand_pts))])
        obj_masks, obj_scores, _ = self._predictor.predict(
            point_coords=all_pts,
            point_labels=all_lbl,
            box=bbox,
            multimask_output=True,
        )
        best = self._select_mask(obj_masks, obj_scores, obj_pos, hand_pts)
        obj_mask = obj_masks[best].astype(np.uint8)
        obj_mask = self._keep_component_near(obj_mask, obj_pos[0])
        obj_mask[hand_mask > 0] = 0  # safety: never overlap the hand

        return {
            "object_mask": obj_mask,
            "hand_mask": hand_mask,
            "bbox": bbox,
            "score": float(obj_scores[best]),
            "object_prompts": obj_pos,
        }

    # --------------------------- Internals ---------------------------

    @staticmethod
    def _landmarks_to_px(landmarks, w, h):
        pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks])
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        return pts.astype(np.int32)

    @classmethod
    def _build_bbox(cls, landmarks, w, h):
        def to_px(lm):
            return np.array([lm.x * w, lm.y * h])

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

        far = ft_centroid + dir_unit * hand_size * cls.HAND_FAR
        left = ft_centroid + perp_unit * hand_size * cls.HAND_LATERAL
        right = ft_centroid - perp_unit * hand_size * cls.HAND_LATERAL

        bbox_pts = np.vstack([all_lms, far, left, right])
        pad = hand_size * cls.HAND_PAD
        bbox = np.array([
            max(0, int(bbox_pts[:, 0].min() - pad)),
            max(0, int(bbox_pts[:, 1].min() - pad)),
            min(w - 1, int(bbox_pts[:, 0].max() + pad)),
            min(h - 1, int(bbox_pts[:, 1].max() + pad)),
        ])
        return bbox, ft_centroid, hand_size

    @classmethod
    def _sample_ring(cls, bbox, hand_mask, ft_centroid):
        k = cls.RING_WIDTH * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(hand_mask, kernel)
        ring = (dilated > 0) & (hand_mask == 0)

        x0, y0, x1, y1 = bbox
        bbox_region = np.zeros_like(hand_mask, dtype=bool)
        bbox_region[y0:y1, x0:x1] = True
        ring &= bbox_region

        ys, xs = np.where(ring)
        if len(xs) == 0:
            return np.zeros((0, 2), dtype=np.int32)

        d2 = (xs - ft_centroid[0]) ** 2 + (ys - ft_centroid[1]) ** 2
        order = np.argsort(d2)

        selected = []
        ms2 = cls.MIN_PROMPT_SPACING ** 2
        for idx in order:
            x, y = int(xs[idx]), int(ys[idx])
            if all((x - sx) ** 2 + (y - sy) ** 2 > ms2 for sx, sy in selected):
                selected.append((x, y))
                if len(selected) >= cls.NUM_OBJECT_PROMPTS:
                    break
        return np.array(selected, dtype=np.int32) if selected \
            else np.zeros((0, 2), dtype=np.int32)

    @staticmethod
    def _keep_component_near(mask, point):
        n, labels = cv2.connectedComponents(mask)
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

    @staticmethod
    def _select_mask(masks, scores, pos_pts, neg_pts):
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
