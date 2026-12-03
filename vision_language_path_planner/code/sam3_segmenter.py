
from pathlib import Path

import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image as PILImage
from typing import Tuple

from transformers import Sam3Model, Sam3Processor

try:
    from mask_contour_utils import MaskContourUtils
    _HAS_CONTOUR_UTILS = True
except Exception:
    MaskContourUtils = None
    _HAS_CONTOUR_UTILS = False


class Sam3Segmenter:
    def __init__(self, model_name: str = "facebook/sam3", device: str = None, threshold: float = 0.07, mask_threshold: float = 0.55):

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Sam3Model.from_pretrained(model_name).to(self.device)
        self.processor = Sam3Processor.from_pretrained(model_name)
        self.threshold = threshold
        self.mask_threshold = mask_threshold

    # Core segmentation
    def segment(self, image: PILImage.Image, text: str, threshold: float = None, mask_threshold: float = None,
        top_k: int = 1, verbose: bool = True,) -> Tuple[dict, list, tuple]:

        if threshold == None:
            threshold = self.threshold
        if mask_threshold == None:
            mask_threshold = self.mask_threshold

        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        raw_results = self.processor.post_process_instance_segmentation(outputs, threshold=threshold, mask_threshold=mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist() )[0]

        # Adding a fallback in case the object is not detected, it is detected in most cased when object keyword is added...
        
        if len(raw_results['masks']) < 1:
            print(f"Using Fallback keyword with text: {text} object")
            
            inputs = self.processor(images=image, text=text + " object", return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
    
            raw_results = self.processor.post_process_instance_segmentation(outputs, threshold=threshold, mask_threshold=mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist() )[0]

        
        # Adding fallback Level 2  Lower the threshold plus object text
        if len(raw_results['masks']) < 1:
            print(f"Using Fallback keyword with text and lower threshold (0.01): {text} object")
            
            inputs = self.processor(images=image, text=text + " object", return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
    
            raw_results = self.processor.post_process_instance_segmentation(outputs, threshold=0.009, mask_threshold=mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist() )[0]

        if verbose:
            print(f"Found Total {len(raw_results['masks'])} objects with current threshold")

        filtered_results = self._filter_top_masks(raw_results, top_k=top_k)

        if verbose:
            for i in range(len(filtered_results["scores"])):
                print(
                    f"Object {i} score:",
                    filtered_results["scores"][i].cpu().numpy().astype(np.float16),
                    "   Bounding Box:",
                    np.round(filtered_results["boxes"][i].cpu().numpy()).astype(int),
                    "   Mask Shape:",
                    filtered_results["masks"][0].shape,
                )
        BBOX = list(np.round(filtered_results["boxes"].cpu().numpy()).astype(np.int32)[0])

        # The geometric center of the bounding box is NOT reliable for
        # asymmetric shapes (e.g. a right triangle): the bbox mid-point can
        # fall completely outside the mask. Use the mask-contour centroid
        # (mean of the boundary points) instead, and fall back to the bbox
        # centre only if contour extraction is unavailable.
        center = None
        if _HAS_CONTOUR_UTILS:
            try:
                contour_pts = MaskContourUtils.get_contour_coordinates(
                    filtered_results, compression=0
                )
                if contour_pts is not None and len(contour_pts) > 0:
                    pts = np.asarray(contour_pts, dtype=float)
                    center = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
            except Exception:
                center = None
        if center is None:
            center = ((BBOX[0] + BBOX[2]) / 2, (BBOX[1] + BBOX[3]) / 2)

        return filtered_results, BBOX, center

    def segment_and_visualize(self, image: PILImage.Image, text: str, threshold: float = None, mask_threshold: float = None,
        top_k: int = 1, show_masks: bool = True, verbose: bool = True,) -> Tuple[dict, list, tuple]:

        if threshold == None:
            threshold = self.threshold
        if mask_threshold == None:
            mask_threshold = self.mask_threshold
            
        filtered_results, BBOX, center = self.segment(image, text, threshold=threshold,  mask_threshold=mask_threshold, 
                                                      top_k=top_k, verbose=verbose,)
        self.visualize(image, filtered_results, show_masks=show_masks)
        return filtered_results, BBOX, center

    # Visualization
    def visualize(self, image: PILImage.Image, filtered_results: dict, show_masks: bool = False):

        result_boxes = filtered_results["boxes"]
        result_scores = filtered_results["scores"]

        if show_masks:
            image = self._overlay_masks(image, filtered_results["masks"])

        n_boxes = len(result_boxes)

        fig, ax = plt.subplots()
        ax.imshow(image)

        cmap = plt.cm.get_cmap("rainbow", n_boxes + 1)

        for i in range(n_boxes):
            xmin, ymin, xmax, ymax = np.round(result_boxes[i].cpu().numpy()).astype(int)
            #print(f"BBOX: {xmin, ymin, xmax, ymax}")
            score = result_scores[i].cpu().item()

            width = xmax - xmin
            height = ymax - ymin
            box_color = cmap(i)

            rect = patches.Rectangle(
                (xmin, ymin), width, height,
                linewidth=1, edgecolor=box_color, facecolor="none",
            )
            ax.add_patch(rect)
            label_text = f"Object {i}: Score: {score:.4f}"

            ax.text(
                xmin, ymin - 8 if ymin - 8 > 10 else ymin + 15,
                label_text, color="white", fontsize=10, fontweight="bold",
                bbox=dict(facecolor=box_color, alpha=0.8, pad=2, edgecolor="none"),
            )

        ax.axis("on")
        plt.tight_layout()
        plt.show()

    # Cleanup
    def unload(self, verbose: bool = True):

        import gc

        had_model = hasattr(self, "model") and self.model is not None

        # Move model off GPU first, then drop references.
        if had_model:
            try:
                self.model.to("cpu")
            except Exception:
                pass

        self.model = None
        self.processor = None

        gc.collect()

        # Release cached CUDA memory back to the driver.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        if verbose:
            status = "unloaded" if had_model else "was already unloaded"
            print(f"Sam3Segmenter model {status}; VRAM cache cleared.")

    def is_loaded(self) -> bool:
        return getattr(self, "model", None) is not None

    def reload(self, model_name: str = "facebook/sam3", device: str = None):
        self.device = device or getattr(self, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Sam3Model.from_pretrained(model_name).to(self.device)
        self.processor = Sam3Processor.from_pretrained(model_name)

    # Internal helpers
    @staticmethod
    def _filter_top_masks(results: dict, top_k: int = 1) -> dict:

        scores = results["scores"]
        masks = results["masks"]
        boxes = results["boxes"]

        num_to_keep = min(top_k, len(scores))

        filtered_results = {}

        if num_to_keep > 0:
            top_scores, top_indices = torch.topk(scores, k=num_to_keep, largest=True)
            filtered_results["masks"] = masks[top_indices]
            filtered_results["boxes"] = boxes[top_indices]
            filtered_results["scores"] = top_scores
        else:
            filtered_results["masks"] = torch.empty(0, *masks.shape[1:], dtype=masks.dtype, device=masks.device)
            filtered_results["boxes"] = torch.empty(0, 4, dtype=boxes.dtype, device=boxes.device)
            filtered_results["scores"] = torch.empty(0, dtype=scores.dtype, device=scores.device)

        return filtered_results

    @staticmethod
    def _overlay_masks(image: PILImage.Image, masks) -> PILImage.Image:

        image = image.convert("RGBA")
        masks = 255 * masks.cpu().numpy().astype(np.uint8)

        n_masks = masks.shape[0]
        cmap = matplotlib.colormaps.get_cmap("rainbow").resampled(n_masks)
        colors = [tuple(int(c * 255) for c in cmap(i)[:3]) for i in range(n_masks)]

        for mask, color in zip(masks, colors):
            mask = PILImage.fromarray(mask)
            overlay = PILImage.new("RGBA", image.size, color + (0,))
            alpha = mask.point(lambda v: int(v * 0.5))
            overlay.putalpha(alpha)
            image = PILImage.alpha_composite(image, overlay)
        return image
