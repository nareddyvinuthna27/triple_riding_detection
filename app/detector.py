"""YOLO object detector wrapper supporting standard COCO weights and custom helmet weights."""

from pathlib import Path
from typing import Any
import cv2
import numpy as np
import torch
from ultralytics import YOLO

cv2.setNumThreads(0)
torch.set_num_threads(1)

BASE_DIR = Path(__file__).resolve().parent.parent
CUSTOM_WEIGHTS = BASE_DIR / "weights" / "best.pt"
DEFAULT_WEIGHTS = BASE_DIR / "yolo11n.pt"

# Standard COCO class IDs used by yolo11n.pt out of the box
COCO_PERSON_ID = 0
COCO_MOTORCYCLE_ID = 3


class TrafficDetector:
    """Loads custom helmet/triple-riding weights if present, else falls back to YOLO11n."""

    def __init__(self, conf_threshold: float = 0.35) -> None:
        self.conf_threshold = conf_threshold
        self.using_custom = CUSTOM_WEIGHTS.exists()
        if self.using_custom:
            model_source = str(CUSTOM_WEIGHTS)
        elif DEFAULT_WEIGHTS.exists():
            model_source = str(DEFAULT_WEIGHTS)
        else:
            model_source = "yolo11n.pt"
        self.model = YOLO(model_source)

    def detect(self, frame: np.ndarray) -> dict[str, list[dict[str, Any]]]:
        """Run YOLO inference and group bounding boxes by motorcycle, rider, and helmet state."""
        device = 0 if torch.cuda.is_available() else "cpu"
        results = self.model.predict(
            source=frame, conf=self.conf_threshold, device=device, verbose=False
        )
        grouped: dict[str, list[dict[str, Any]]] = {
            "motorcycles": [],
            "riders": [],
            "helmets": [],
            "no_helmets": [],
        }
        if not results:
            return grouped

        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = round(float(box.conf[0]), 3)
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            item = {"bbox": [x1, y1, x2, y2], "conf": conf}

            if self.using_custom:
                label = str(names.get(cls_id, "")).lower()
                if "motorcycle" in label or "bike" in label:
                    grouped["motorcycles"].append(item)
                elif "rider" in label or "person" in label:
                    grouped["riders"].append(item)
                elif "no_helmet" in label or "no-helmet" in label or "without" in label:
                    grouped["no_helmets"].append(item)
                elif "helmet" in label:
                    grouped["helmets"].append(item)
            else:
                if cls_id == COCO_MOTORCYCLE_ID:
                    grouped["motorcycles"].append(item)
                elif cls_id == COCO_PERSON_ID:
                    grouped["riders"].append(item)

        return grouped
