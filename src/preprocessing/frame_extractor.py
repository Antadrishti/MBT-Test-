from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.preprocessing.video_loader import VideoFrames, load_video
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class FrameExtractor:
    def __init__(self, target_size: Tuple[int, int] = (256, 256), target_fps: float = 24.0):
        self.target_size = target_size
        self.target_fps = target_fps

    def extract(
        self, video_path: str, max_frames: Optional[int] = None, convert_rgb: bool = True
    ) -> VideoFrames:
        video = load_video(video_path, target_fps=self.target_fps, max_frames=max_frames, convert_rgb=convert_rgb)
        resized_frames: List[np.ndarray] = []
        for frame in video.frames:
            resized = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
            resized_frames.append(resized)
        logger.info("Extracted %d resized frames (%dx%d)", len(resized_frames), *self.target_size)
        return VideoFrames(
            frames=resized_frames,
            fps=video.fps,
            size=self.target_size,
            timestamps=video.timestamps,
        )
