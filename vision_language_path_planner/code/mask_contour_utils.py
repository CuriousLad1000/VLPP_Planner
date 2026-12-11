from typing import List, Tuple, Union

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


class MaskContourUtils:
    # Mask preparation (shared by both extraction methods)
    @staticmethod
    def _unpack_results(results: dict, index: int = 0) -> Tuple[np.ndarray, np.ndarray]:

        boxes = results["boxes"]
        masks = results["masks"]

        if len(boxes) == 0:
            raise ValueError("results contains no boxes/masks to extract.")
        if index >= len(boxes):
            raise IndexError(f"index {index} out of range for {len(boxes)} result(s).")

        box = boxes[index]
        mask = masks[index]

        if isinstance(box, torch.Tensor):
            box = box.cpu().numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        bbox = np.round(np.asarray(box)).astype(np.int32)
        return bbox, np.asarray(mask)

    @staticmethod
    def _mask_roi_to_smoothed_8bit(raw_mask_array: np.ndarray, bbox: Union[list, tuple, np.ndarray], 
                                   pad: int = 5 ) -> Tuple[np.ndarray, int, int]:

        mask_2d = raw_mask_array.squeeze()
        mask_8bit = (mask_2d.astype(np.uint8)) * 255

        x_min, y_min, x_max, y_max = bbox
        
        # Ensure bbox doesn't exceed image bounds
        h, w = mask_8bit.shape
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w, x_max), min(h, y_max)

        roi = mask_8bit[y_min:y_max, x_min:x_max]

        # Pad the ROI so edges touching the bounding box don't get cut off
        roi_padded = np.pad(roi, pad, mode='constant', constant_values=0)

        # Anti-aliasing: Blur the sharp pixelated steps, then re-threshold for smooth curves
        blurred = cv2.GaussianBlur(roi_padded, (5, 5), 0)
        _, smoothed = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

        # Return the smoothed mask and the adjusted global offset (accounting for padding)
        return smoothed, x_min - pad, y_min - pad

    # Contour extraction
    @staticmethod
    def get_contour_coordinates(results: dict, compression: float = 0.005, index: int = 0,) -> List[Tuple[int, int]]:

        bbox, raw_mask_array = MaskContourUtils._unpack_results(results, index=index)
        smoothed_mask, offset_x, offset_y = MaskContourUtils._mask_roi_to_smoothed_8bit(raw_mask_array, bbox)

        contours, _ = cv2.findContours(smoothed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return []

        # Use the largest contour
        cnt = max(contours, key=cv2.contourArea)

        if compression > 0:
            perimeter = cv2.arcLength(cnt, closed=True)
            # Standard Douglas-Peucker epsilon calculation
            epsilon = compression * perimeter
            cnt = cv2.approxPolyDP(cnt, epsilon=epsilon, closed=True)

        global_coordinates = []
        for point in cnt:
            local_x, local_y = point.ravel()
            global_coordinates.append((int(local_x) + offset_x, int(local_y) + offset_y))

        return global_coordinates

    @staticmethod
    def get_fixed_num_points(results: dict, num_points: int = 100, index: int = 0, ) -> List[Tuple[int, int]]:

        bbox, raw_mask_array = MaskContourUtils._unpack_results(results, index=index)
        smoothed_mask, offset_x, offset_y = MaskContourUtils._mask_roi_to_smoothed_8bit(raw_mask_array, bbox)

        contours, _ = cv2.findContours(smoothed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return []

        cnt = max(contours, key=cv2.contourArea)
        pts = cnt.reshape(-1, 2)
        if len(pts) < 3:
            return []

        perimeter = cv2.arcLength(cnt, True)
        epsilon = 0.002 * perimeter
        
        corners = cv2.approxPolyDP(cnt, epsilon, True).reshape(-1, 2)
        while len(corners) >= num_points * 0.75 and epsilon < perimeter * 0.5:
            epsilon *= 1.2
            corners = cv2.approxPolyDP(cnt, epsilon, True).reshape(-1, 2)

        diffs = np.linalg.norm(pts[:, None, :] - corners[None, :, :], axis=-1)
        indices = np.argmin(diffs, axis=0)
        
        sorted_order = np.argsort(indices)
        indices = indices[sorted_order]
        corners = corners[sorted_order]

        segment_lengths = []
        for i in range(len(indices)):
            start_idx = indices[i]
            end_idx = indices[(i + 1) % len(indices)]
            if end_idx < start_idx:
                segment = np.concatenate([pts[start_idx:], pts[:end_idx + 1]])
            else:
                segment = pts[start_idx:end_idx + 1]
                
            seg_len = np.sum(np.hypot(np.diff(segment[:, 0]), np.diff(segment[:, 1])))
            segment_lengths.append(seg_len)

        total_len = sum(segment_lengths)
        if total_len == 0: total_len = 1e-5 # Prevent division by zero
        
        remaining_points = num_points - len(corners)
        allocations = [int(round(remaining_points * (l / total_len))) for l in segment_lengths]

        diff = sum(allocations) - remaining_points
        if diff != 0:
            sorted_segs = np.argsort(segment_lengths)
            for i in range(abs(diff)):
                target_idx = sorted_segs[-(i % len(sorted_segs)) - 1]
                allocations[target_idx] += -1 if diff > 0 else 1

        final_points = []
        for i in range(len(indices)):
            # Always add the critical corner
            final_points.append(corners[i])
            
            n_samples = allocations[i]
            if n_samples > 0:
                start_idx = indices[i]
                end_idx = indices[(i + 1) % len(indices)]
                segment = np.concatenate([pts[start_idx:], pts[:end_idx + 1]]) if end_idx < start_idx else pts[start_idx:end_idx + 1]

                seg_dists = np.hypot(np.diff(segment[:, 0]), np.diff(segment[:, 1]))
                cum_dist = np.concatenate([[0], np.cumsum(seg_dists)])
                if cum_dist[-1] > 0:
                    targets = np.linspace(0, cum_dist[-1], n_samples + 2)[1:-1]
                    samp_x = np.interp(targets, cum_dist, segment[:, 0])
                    samp_y = np.interp(targets, cum_dist, segment[:, 1])
                    for sx, sy in zip(samp_x, samp_y):
                        final_points.append((sx, sy))

        return [
            (int(round(x)) + offset_x, int(round(y)) + offset_y)
            for x, y in final_points
        ]

    # Visualization
    @staticmethod
    def overlay_points_vis(image: Union[str, Image.Image], points: List[Tuple[float, float]], marker_radius: int = 3,
        dot_color: Tuple[int, int, int] = (255, 0, 0), line_color: Tuple[int, int, int] = (0, 255, 0),
        line_width: int = 2, connect_dots: bool = True, title: str = "Selected pixels",
        out_path: str = None, ) -> Image.Image:

        img = Image.open(image).convert("RGB") if isinstance(image, str) else image.copy().convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size

        pts = [
            (int(round(x)), int(round(y)))
            for x, y in points
            if 0 <= round(x) < w and 0 <= round(y) < h
        ]

        if connect_dots and len(pts) >= 2:

            closed_pts = pts # + [pts[0]]
            draw.line(closed_pts, fill=line_color, width=line_width, joint="curve")

        for x, y in pts:
            img.putpixel((x, y), (255, 255, 0))
            draw.ellipse(
                [x - marker_radius, y - marker_radius, x + marker_radius, y + marker_radius], outline=dot_color, width=2,)

        if out_path is not None:
            img.save(out_path)

        plt.figure(figsize=(7, 5))
        plt.imshow(img, origin="upper")
        plt.title(title)
        plt.axis("off")
        plt.tight_layout()
        plt.show()

        return img
