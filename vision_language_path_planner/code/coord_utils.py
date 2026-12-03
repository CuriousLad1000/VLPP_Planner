from __future__ import annotations

from typing import List, Sequence, Tuple
import base64, io
from PIL import Image as PILImage
import numpy as np
import json
import re


NORM_MAX = 1000  # normalized coordinates span [0, NORM_MAX]


def norm_x(x: float, width: int) -> float:
    return max(0.0, min(float(NORM_MAX), float(x) * NORM_MAX / float(width)))


def norm_y(y: float, height: int) -> float:
    return max(0.0, min(float(NORM_MAX), float(y) * NORM_MAX / float(height)))


def denorm_x(x: float, width: int) -> float:
    return float(x) * float(width) / NORM_MAX


def denorm_y(y: float, height: int) -> float:
    return float(y) * float(height) / NORM_MAX


def normalize_point(pt: Sequence[float], width: int, height: int) -> Tuple[float, float]:
    return norm_x(pt[0], width), norm_y(pt[1], height)


def denormalize_point(pt: Sequence[float], width: int, height: int) -> Tuple[float, float]:
    return denorm_x(pt[0], width), denorm_y(pt[1], height)


def normalize_points(pts: Sequence[Sequence[float]], width: int, height: int, as_int: bool = True) -> List[Tuple]:
    out = []
    for x, y in pts:
        nx, ny = norm_x(x, width), norm_y(y, height)
        if as_int:
            out.append((int(round(nx)), int(round(ny))))
        else:
            out.append((nx, ny))
    return out


def denormalize_points(pts: Sequence[Sequence[float]], width: int, height: int, as_int: bool = True) -> List[Tuple]:

    out = []
    for x, y in pts:
        px, py = denorm_x(x, width), denorm_y(y, height)
        if as_int:
            # CRITICAL: int() truncation, NOT round(), to match Qwen2-VL
            out.append((int(px), int(py)))
        else:
            out.append((px, py))
    return out


def normalize_bbox(bbox_xyxy: Sequence[float], width: int, height: int) -> List[int]:
    x_min, y_min, x_max, y_max = bbox_xyxy
    return [
        int(round(norm_x(x_min, width))),
        int(round(norm_y(y_min, height))),
        int(round(norm_x(x_max, width))),
        int(round(norm_y(y_max, height))),
    ]


def normalize_spacing_old(spacing: float, width: int, height: int) -> float:

    avg_factor = 0.5 * (NORM_MAX / float(width) + NORM_MAX / float(height))
    return spacing * avg_factor

def normalize_spacing(spacing: float, width: int, height: int) -> float:
    # """
    # Convert a pixel spacing into normalized units.

    # Spacing is a scalar with no single axis, so we scale it by the *average*
    # axis factor. This keeps scan-line density roughly proportional after
    # normalization; the exact value is not critical for a valid coverage path.
    # """
    # avg_factor = 0.5 * (NORM_MAX / float(width) + NORM_MAX / float(height))
    return spacing #* avg_factor


# Convenience alias matching the answer-side use case.
def denormalize_answer(coords: Sequence[Sequence[float]], width: int, height: int) -> List[Tuple[int, int]]:
    return denormalize_points(coords, width, height, as_int=True)


def clean_message_format(batch):
    cleaned_messages = []
    for messages in batch["messages"]:
        cleaned = []
        for msg in messages:
            new_content = []
            for item in msg["content"]:
                new_item = {k: v for k, v in item.items() if v is not None}
                if new_item.get("type") == "image" and isinstance(new_item.get("image"), dict):
                    img_bytes = new_item["image"]["bytes"]
                    new_item["image"] = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                new_content.append(new_item)
            cleaned.append({"role": msg["role"], "content": new_content})
        cleaned_messages.append(cleaned)
    return {"messages": cleaned_messages}



ANSWER_FORMAT = """Output your answer as:
<answer>
{"Coordinates":[(x1,y1),(x2,y2),...],"Selected_Pattern":"<name/params>","Reason":"<why this pattern>"}
</answer>"""

def _format_contour(points):
    return "[" + ", ".join(f"({x},{y})" for x, y in points) + "]"


def _build_user_text(bbox, center, contour, task):
    x_min, y_min, x_max, y_max = bbox
    cx, cy = center
    geometry = (
        "Object Geometry:\n"
        "  Coordinate space : normalized to 0-1000 (per axis)\n"
        f"  Bounding box    : [x_min={x_min}, y_min={y_min}, x_max={x_max}, y_max={y_max}]\n"
        f"  Center          : (cx={int(cx)}, cy={int(cy)})\n"
        f"  Contour ({len(contour)} pts): {_format_contour(contour)}\n"
    )
    return f"{geometry}\nTask:\n  {task}\n\n{ANSWER_FORMAT}"


def pil_to_data_uri(img):
    if isinstance(img, np.ndarray):
        img = PILImage.fromarray(img)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_messages(bbox=None, center=None, contour=None, task=None, image=None, SYSTEM_PROMPT=None, Gen=False):
    messages = []
    
    # 1. Dynamically add System Prompt if provided
    if SYSTEM_PROMPT:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
        
    # 2. Build the User Content list dynamically
    user_content = []
    
    # Add image if present
    if image is not None:
        user_content.append({"type": "image_url",   
                             "image_url": {"url": pil_to_data_uri(image)} 
                            })
        
    # check if text block is based on Gen flag make sure other required params are presnt
    text_content = task if Gen else _build_user_text(bbox, center, contour, task)
    
    # Add text if present
    if text_content:
        user_content.append({
            "type": "text", 
            "text": text_content
        })
        
    # 3. Append the user payload if it contains any content
    if user_content:
        messages.append({
            "role": "user",
            "content": user_content
        })
        
    return messages


def extract_answer_json(raw_text):
    if isinstance(raw_text, dict):
        return raw_text

    match = re.search(r"<answer>\s*(\{.*?\})\s*</answer>", raw_text, re.DOTALL)
    json_str = match.group(1) if match else raw_text.strip()

    json_str = re.sub(
        r"\((\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*)\)",
        r"[\1]",
        json_str,
    )
    return json.loads(json_str)