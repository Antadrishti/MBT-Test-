from typing import Dict, Iterable, List, Tuple
import math
import numpy as np


def compute_angle(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Compute the angle ABC (in degrees) given three points."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(math.degrees(math.acos(cos_angle)))


def keypoints_list_to_map(keypoints: List[Dict[str, float]], names: Iterable[str]) -> Dict[str, Tuple[float, float]]:
    """Map ordered keypoints to a named dictionary."""
    mapping: Dict[str, Tuple[float, float]] = {}
    for name, kp in zip(names, keypoints):
        mapping[name] = (kp["x"], kp["y"])
    return mapping


def extract_pose_metrics(keypoints: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
    """
    Extract a minimal set of biomechanical metrics from named keypoints.
    Returns an empty dict when required landmarks are missing.
    """
    required = ["left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_hip"]
    if any(k not in keypoints for k in required):
        return {}

    left_elbow = compute_angle(
        keypoints["left_shoulder"], keypoints["left_elbow"], keypoints["left_wrist"]
    )
    shoulder_flex = compute_angle(
        keypoints["right_hip"], keypoints["right_shoulder"], keypoints["left_elbow"]
    )
    trunk_rotation = compute_angle(
        keypoints["left_shoulder"], keypoints["right_shoulder"], keypoints["right_hip"]
    )
    return {
        "left_elbow_extension_deg": left_elbow,
        "shoulder_flexion_deg": shoulder_flex,
        "trunk_rotation_deg": trunk_rotation,
    }
