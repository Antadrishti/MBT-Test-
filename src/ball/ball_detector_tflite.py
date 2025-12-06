from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _load_interpreter(model_path: str):
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("TensorFlow Lite interpreter is unavailable; ensure tensorflow-macos is installed") from exc
    interpreter = Interpreter(model_path=model_path, experimental_delegates=None)
    interpreter.allocate_tensors()
    return interpreter


@dataclass
class BallDetection:
    frame_index: int
    center: Tuple[float, float]
    score: float


class BallDetector:
    def __init__(
        self,
        model_path: Optional[str] = None,
        input_size: Tuple[int, int] = (256, 256),
        hsv_range: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = ((20, 100, 100), (40, 255, 255)),
    ):
        self.model_path = model_path
        self.input_size = input_size
        self.hsv_range = hsv_range
        self.interpreter = _load_interpreter(model_path) if model_path else None
        if model_path:
            logger.info("Loaded ball detector model from %s", model_path)

    def _detect_hsv(self, frame: np.ndarray) -> Tuple[Tuple[float, float], float]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array(self.hsv_range[0]), np.array(self.hsv_range[1]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return (0.0, 0.0), 0.0
        contour = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(contour)
        score = float(min(contour.shape[0], 100) / 100.0)
        return (float(x), float(y)), score

    def _detect_tflite(self, frame: np.ndarray) -> Tuple[Tuple[float, float], float]:
        resized = cv2.resize(frame, self.input_size)
        input_tensor = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
        assert self.interpreter is not None
        input_details = self.interpreter.get_input_details()[0]
        self.interpreter.set_tensor(input_details["index"], input_tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.interpreter.get_output_details()[0]["index"])
        if output.ndim == 3:
            output = output[0]
        best_score = 0.0
        best_center = (0.0, 0.0)
        for det in output:
            if len(det) < 6:
                continue
            x_center, y_center, w, h, score, cls = det[:6]
            if score > best_score:
                best_score = float(score)
                best_center = (float(x_center * frame.shape[1]), float(y_center * frame.shape[0]))
        return best_center, best_score

    def detect(self, frame: np.ndarray, frame_index: int) -> Optional[BallDetection]:
        """Return the detected ball center for a frame, or None if not found."""
        if self.interpreter:
            center, score = self._detect_tflite(frame)
        else:
            center, score = self._detect_hsv(frame)
        if score <= 0.0:
            return None
        return BallDetection(frame_index=frame_index, center=center, score=score)
