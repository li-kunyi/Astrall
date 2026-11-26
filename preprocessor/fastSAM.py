import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "thirdparty"))



class FastSAMProcessor:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        image_size: int = 1024,
        confidence_threshold: float = 0.4,
        box_iou_threshold: float = 0.8,
        mask_iou_threshold: float = 0.8,
        containment_threshold: float = 0.9,
    ):
        fastsam_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "thirdparty",
            "FastSAM",
        )
        if fastsam_path in sys.path:
            sys.path.remove(fastsam_path)
        sys.path.insert(0, fastsam_path)

        from thirdparty.FastSAM.fastsam import FastSAM

        self.model = FastSAM(model_path)
        self.device = device
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold
        self.box_iou_threshold = box_iou_threshold
        self.mask_iou_threshold = mask_iou_threshold
        self.containment_threshold = containment_threshold

    @staticmethod
    def automask_generation(
        masks: np.ndarray,
        scores: np.ndarray,
        iou_threshold: float = 0.8,
        containment_threshold: float = 0.9,
    ) -> np.ndarray:
        """Greedy mask NMS followed by exclusive pixel assignment and background fill."""
        if masks.ndim != 3:
            raise ValueError(f"Expected masks with shape (N, H, W), got {masks.shape}")
        if scores.ndim != 1 or len(scores) != len(masks):
            raise ValueError("There must be exactly one confidence score per mask.")

        masks = masks.astype(bool, copy=False)
        areas = np.count_nonzero(masks, axis=(1, 2))
        order = np.argsort(-scores, kind="stable")
        kept = []

        for candidate_idx in order:
            candidate_area = areas[candidate_idx]
            if candidate_area == 0:
                continue

            is_duplicate = False
            for kept_idx in kept:
                intersection = np.count_nonzero(masks[candidate_idx] & masks[kept_idx])
                union = candidate_area + areas[kept_idx] - intersection
                iou = intersection / union
                containment = intersection / min(candidate_area, areas[kept_idx])
                area_ratio = max(candidate_area, areas[kept_idx]) / min(
                    candidate_area, areas[kept_idx]
                )
                if iou >= iou_threshold or (
                    containment >= containment_threshold and area_ratio <= 1.5
                ):
                    is_duplicate = True
                    break

            if not is_duplicate:
                kept.append(candidate_idx)

        label_map = np.full(masks.shape[1:], -1, dtype=np.int32)
        next_label = 0
        for mask_idx in kept:
            pixels = masks[mask_idx] & (label_map == -1)
            if pixels.any():
                label_map[pixels] = next_label
                next_label += 1

        label_map[label_map == -1] = next_label
        return label_map

    @staticmethod
    def _segment_crop(image: np.ndarray, mask: np.ndarray, empty_bg: bool) -> np.ndarray:
        ys, xs = np.where(mask)
        y1, y2 = ys.min(), ys.max() + 1
        x1, x2 = xs.min(), xs.max() + 1

        if empty_bg:
            crop = image[y1:y2, x1:x2].copy()
            crop[~mask[y1:y2, x1:x2]] = 0
            return crop

        height, width = y2 - y1, x2 - x1
        side = max(height, width)
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        square_x1 = center_x - side // 2
        square_y1 = center_y - side // 2
        square_x2, square_y2 = square_x1 + side, square_y1 + side
        if square_x1 < 0 or square_y1 < 0 or square_x2 > image.shape[1] or square_y2 > image.shape[0]:
            return image[y1:y2, x1:x2].copy()
        return image[square_y1:square_y2, square_x1:square_x2].copy()

    @staticmethod
    def _pad_and_resize(image: np.ndarray, size: int = 224) -> np.ndarray:
        height, width = image.shape[:2]
        side = max(height, width)
        padded = np.zeros((side, side, 3), dtype=np.uint8)
        if height > width:
            left = (height - width) // 2
            padded[:, left:left + width] = image
        else:
            top = (width - height) // 2
            padded[top:top + height, :] = image
        return cv2.resize(padded, (size, size))

    def process_images(self, image, name, root_folder, empty_bg=True):
        image_rgb = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2RGB)
        predictions = self.model(
            Image.fromarray(image_rgb),
            device=self.device,
            retina_masks=True,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.box_iou_threshold,
        )
        if predictions is None:
            raise RuntimeError(f"FastSAM inference failed for image {name}.")

        if predictions and predictions[0].masks is not None:
            result = predictions[0]
            masks = result.masks.data.detach().cpu().numpy().astype(bool)
            scores = result.boxes.conf.detach().cpu().numpy()
            if masks.shape[1:] != image_rgb.shape[:2]:
                raise ValueError(
                    f"FastSAM masks for {name} have shape {masks.shape[1:]}, "
                    f"expected {image_rgb.shape[:2]}."
                )
        else:
            height, width = image_rgb.shape[:2]
            masks = np.empty((0, height, width), dtype=bool)
            scores = np.empty((0,), dtype=np.float32)

        seg_map = self.automask_generation(
            masks,
            scores,
            iou_threshold=self.mask_iou_threshold,
            containment_threshold=self.containment_threshold,
        )

        seg_images = []
        for label in np.unique(seg_map):
            mask = seg_map == label
            crop = self._segment_crop(image_rgb, mask, empty_bg)
            seg_images.append(self._pad_and_resize(crop))

        seg_images = np.stack(seg_images).astype(np.float32)
        seg_images = np.transpose(seg_images, (0, 3, 1, 2)) / 255.0

        save_dir = os.path.join(root_folder, "SAM")
        os.makedirs(save_dir, exist_ok=True)
        np.save(
            os.path.join(save_dir, name + ".npy"),
            {
                "seg_images": {"l": seg_images},
                "seg_maps": {"l": seg_map},
            },
        )

        vis_dir = os.path.join(root_folder, "SAM_vis")
        os.makedirs(vis_dir, exist_ok=True)
        vis = np.zeros((*seg_map.shape, 3), dtype=np.uint8)
        rng = np.random.default_rng(0)
        for label in np.unique(seg_map):
            vis[seg_map == label] = rng.integers(0, 256, size=3, dtype=np.uint8)
        cv2.imwrite(
            os.path.join(vis_dir, name + "_l.png"),
            cv2.cvtColor(vis, cv2.COLOR_RGB2BGR),
        )
