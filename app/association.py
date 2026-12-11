"""Spatial rider-to-motorcycle association and traffic violation rule evaluation."""

from typing import Any
import cv2
import numpy as np


def _expand_bike_region(bike_box: list[int]) -> list[int]:
    """Expand motorcycle bounding box upward and slightly outward to cover seated riders."""
    x1, y1, x2, y2 = bike_box
    width = x2 - x1
    height = y2 - y1
    return [
        int(x1 - 0.25 * width),
        int(y1 - 0.85 * height),
        int(x2 + 0.25 * width),
        int(y2 + 0.10 * height),
    ]


def _box_intersection_ratio(inner_box: list[int], region: list[int]) -> float:
    """Compute fraction of inner_box area lying inside the expanded motorcycle region."""
    ix1 = max(inner_box[0], region[0])
    iy1 = max(inner_box[1], region[1])
    ix2 = min(inner_box[2], region[2])
    iy2 = min(inner_box[3], region[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    box_area = max(1, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return inter_area / box_area


def associate_and_check_violations(
    detections: dict[str, list[dict[str, Any]]],
    overlap_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Assign each rider and helmet detection to at most one motorcycle and evaluate violations."""
    bikes = detections["motorcycles"]
    riders = detections["riders"]
    no_helmets = detections["no_helmets"]

    assigned_riders: set[int] = set()
    bike_reports: list[dict[str, Any]] = []

    for bike_idx, bike in enumerate(bikes, start=1):
        region = _expand_bike_region(bike["bbox"])
        matched_riders = []

        for r_idx, rider in enumerate(riders):
            if r_idx in assigned_riders:
                continue
            if _box_intersection_ratio(rider["bbox"], region) >= overlap_threshold:
                assigned_riders.add(r_idx)
                matched_riders.append(rider)

        no_helmet_count = sum(
            1 for nh in no_helmets if _box_intersection_ratio(nh["bbox"], region) >= 0.30
        )

        rider_count = len(matched_riders)
        triple_riding = rider_count >= 3
        helmet_violation = no_helmet_count > 0

        bike_reports.append({
            "motorcycle_id": f"M-{bike_idx}",
            "bike_bbox": bike["bbox"],
            "rider_count": rider_count,
            "triple_riding": triple_riding,
            "no_helmet_count": no_helmet_count,
            "helmet_violation": helmet_violation,
            "matched_riders": [r["bbox"] for r in matched_riders],
        })

    return bike_reports


def annotate_evidence(
    frame: np.ndarray,
    bike_reports: list[dict[str, Any]],
    condition: str,
) -> np.ndarray:
    """Draw bounding boxes and violation tags onto the image for human review."""
    canvas = frame.copy()
    cv2.putText(
        canvas,
        f"Condition: {condition}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 220, 0),
        2,
    )

    for report in bike_reports:
        x1, y1, x2, y2 = report["bike_bbox"]
        is_violation = report["triple_riding"] or report["helmet_violation"]
        color = (0, 0, 255) if is_violation else (0, 200, 0)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        status = f"{report['motorcycle_id']} | Riders: {report['rider_count']}"
        if report["triple_riding"]:
            status += " [TRIPLE RIDING]"
        if report["helmet_violation"]:
            status += " [NO HELMET]"

        cv2.putText(
            canvas,
            status,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

        for rx1, ry1, rx2, ry2 in report["matched_riders"]:
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (255, 165, 0), 2)

    return canvas
