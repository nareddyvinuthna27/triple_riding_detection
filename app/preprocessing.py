"""Image quality inspection and low-light preprocessing using OpenCV."""

import cv2
import numpy as np


def assess_lighting_condition(frame: np.ndarray) -> tuple[str, float]:
    """Classify frame lighting based on mean grayscale brightness (0-255)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    condition = "Night / Low-Light" if mean_brightness < 85.0 else "Day / Clear"
    return condition, round(mean_brightness, 2)


def enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """Apply CLAHE on the L-channel in LAB space to improve dark traffic scenes."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_chan)
    merged = cv2.merge((enhanced_l, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_frame(frame: np.ndarray) -> tuple[np.ndarray, str, float]:
    """Inspect lighting condition and enhance frame automatically if low-light."""
    condition, brightness = assess_lighting_condition(frame)
    processed = enhance_low_light(frame) if condition == "Night / Low-Light" else frame.copy()
    return processed, condition, brightness
