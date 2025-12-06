from typing import Iterable, List, Tuple
import cv2
import numpy as np


def draw_keypoints(frame: np.ndarray, keypoints: Iterable[Tuple[float, float]], color=(0, 255, 0)) -> np.ndarray:
    """Overlay keypoints on a frame."""
    output = frame.copy()
    for x, y in keypoints:
        cv2.circle(output, (int(x), int(y)), radius=3, color=color, thickness=-1)
    return output


def draw_ball_trajectory(
    frame: np.ndarray, positions: List[Tuple[float, float]], color=(0, 128, 255)
) -> np.ndarray:
    """Overlay the ball trajectory on a frame."""
    output = frame.copy()
    for i in range(1, len(positions)):
        cv2.line(
            output,
            (int(positions[i - 1][0]), int(positions[i - 1][1])),
            (int(positions[i][0]), int(positions[i][1])),
            color,
            2,
        )
    return output
