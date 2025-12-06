from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from src.ball.ball_tracker import TrackedBall


@dataclass
class TrajectorySummary:
    release_frame: int
    landing_frame: int
    flight_positions: List[TrackedBall]


def _compute_speeds(positions: List[TrackedBall]) -> np.ndarray:
    coords = np.array([p.center for p in positions], dtype=np.float32)
    diffs = np.diff(coords, axis=0)
    speeds = np.linalg.norm(diffs, axis=1)
    return speeds


def identify_key_frames(tracked: List[TrackedBall]) -> TrajectorySummary:
    if len(tracked) < 3:
        return TrajectorySummary(release_frame=0, landing_frame=max(len(tracked) - 1, 0), flight_positions=tracked)

    speeds = _compute_speeds(tracked)
    median_speed = float(np.median(speeds))
    release_idx = 0
    for i, speed in enumerate(speeds):
        if speed > max(5.0, median_speed * 1.5):
            release_idx = i
            break

    y_positions = [p.center[1] for p in tracked]
    landing_idx = int(np.argmax(y_positions))
    release_frame = tracked[release_idx].frame_index
    landing_frame = tracked[landing_idx].frame_index
    flight_positions = [p for p in tracked if release_frame <= p.frame_index <= landing_frame]
    return TrajectorySummary(
        release_frame=release_frame,
        landing_frame=landing_frame,
        flight_positions=flight_positions,
    )
