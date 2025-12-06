from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class VideoFrames:
    frames: List[np.ndarray]
    fps: float
    size: Tuple[int, int]  # (width, height)
    timestamps: List[float]


def _should_keep_frame(frame_idx: int, source_fps: float, target_fps: Optional[float]) -> bool:
    if not target_fps or target_fps >= source_fps:
        return True
    keep_every = max(int(round(source_fps / target_fps)), 1)
    return frame_idx % keep_every == 0


def load_video(
    path: str,
    target_fps: Optional[float] = 24.0,
    max_frames: Optional[int] = None,
    convert_rgb: bool = True,
) -> VideoFrames:
    """
    Load a video into memory with optional downsampling.

    Args:
        path: Path to video file.
        target_fps: Downsample frame rate; keep native when None.
        max_frames: Optional cap on frames to load.
        convert_rgb: Convert BGR (OpenCV) to RGB.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video at {path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: List[np.ndarray] = []
    timestamps: List[float] = []
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if not _should_keep_frame(idx, source_fps, target_fps):
            idx += 1
            continue
        if convert_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        timestamps.append(idx / source_fps)
        idx += 1
        if max_frames and len(frames) >= max_frames:
            break

    cap.release()
    if not frames:
        raise ValueError("No frames loaded from video")

    logger.info("Loaded %d frames at target %.2f FPS", len(frames), target_fps or source_fps)
    height, width = frames[0].shape[:2]
    fps_out = target_fps or source_fps
    return VideoFrames(frames=frames, fps=fps_out, size=(width, height), timestamps=timestamps)
