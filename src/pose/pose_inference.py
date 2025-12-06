from dataclasses import dataclass
from typing import Dict, List, Tuple
import cv2
import numpy as np

from src.utils.logging_utils import get_logger
from src.utils.smoothing import smooth_keypoints

logger = get_logger(__name__)


def _load_interpreter(model_path: str):
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter  # type: ignore
    except Exception as exc:  # pragma: no cover - tensorflow may be absent
        raise ImportError("TensorFlow Lite interpreter is unavailable; ensure tensorflow-macos is installed") from exc
    interpreter = Interpreter(model_path=model_path, experimental_delegates=None)
    interpreter.allocate_tensors()
    return interpreter


@dataclass
class PoseOutput:
    frame_index: int
    keypoints: List[Dict[str, float]]


class PoseEstimator:
    def __init__(self, model_path: str, input_size: Tuple[int, int] = (192, 192), score_threshold: float = 0.05):
        self.model_path = model_path
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.interpreter = _load_interpreter(model_path)
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        logger.info("Loaded pose model from %s", model_path)

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame, self.input_size)
        normalized = resized.astype(np.float32) / 255.0
        return np.expand_dims(normalized, axis=0)

    def _postprocess(self, raw_output: np.ndarray) -> List[Dict[str, float]]:
        if raw_output.ndim == 4:
            raw_output = raw_output[0, 0]  # (num_keypoints, 3)
        keypoints = []
        for kp in raw_output:
            x, y, score = float(kp[1]), float(kp[0]), float(kp[2])
            keypoints.append({"x": x, "y": y, "score": score})
        return keypoints

    def infer(self, frame: np.ndarray, frame_index: int) -> PoseOutput:
        """Run pose inference on a single frame."""
        input_tensor = self._preprocess(frame)
        self.interpreter.set_tensor(self.input_details[0]["index"], input_tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])
        keypoints = self._postprocess(output)
        filtered = [kp for kp in keypoints if kp["score"] >= self.score_threshold]
        if not filtered:
            filtered = keypoints  # retain all if none meet threshold, to allow centroid motion
        if len(filtered) >= 2:
            filtered_coords = [(kp["x"], kp["y"], kp["score"]) for kp in filtered]
            smoothed = smooth_keypoints(filtered_coords, method="ema")
            filtered = [
                {"x": float(pt[0]), "y": float(pt[1]), "score": float(pt[2])} for pt in smoothed
            ]
        return PoseOutput(frame_index=frame_index, keypoints=filtered)

    def run_batch(self, frames: List[np.ndarray]) -> List[PoseOutput]:
        outputs: List[PoseOutput] = []
        for idx, frame in enumerate(frames):
            outputs.append(self.infer(frame, idx))
        return outputs
