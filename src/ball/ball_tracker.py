from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np

from src.ball.ball_detector_tflite import BallDetection
from src.utils.smoothing import smooth_ball_positions


@dataclass
class TrackedBall:
    frame_index: int
    center: Tuple[float, float]
    score: float


def _interpolate_missing(points: List[Optional[BallDetection]], total_frames: int) -> List[Optional[BallDetection]]:
    """Fill missing detections by simple forward-fill interpolation."""
    filled: List[Optional[BallDetection]] = [None] * total_frames
    last_det: Optional[BallDetection] = None
    for i in range(total_frames):
        det = points[i] if i < len(points) else None
        if det is not None:
            last_det = det
            filled[i] = det
        elif last_det is not None:
            filled[i] = BallDetection(frame_index=i, center=last_det.center, score=last_det.score * 0.9)
    return filled


def track_sequence(
    detections: Sequence[Optional[BallDetection]], total_frames: int
) -> List[TrackedBall]:
    """
    Turn per-frame detections into a continuous trajectory by filling gaps and smoothing.

    Args:
        detections: Sequence of detections (may contain None).
        total_frames: Expected frame count for the sequence.
    """
    filled = _interpolate_missing(list(detections), total_frames=total_frames)
    centers = [np.array(det.center) for det in filled if det is not None]
    smoothed = smooth_ball_positions(centers)
    tracked: List[TrackedBall] = []
    smoothed_idx = 0
    for i in range(total_frames):
        det = filled[i]
        if det is None:
            continue
        center = smoothed[smoothed_idx] if smoothed_idx < len(smoothed) else det.center
        tracked.append(TrackedBall(frame_index=i, center=(float(center[0]), float(center[1])), score=det.score))
        smoothed_idx += 1
    return tracked
