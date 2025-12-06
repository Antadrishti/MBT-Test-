from dataclasses import dataclass
from typing import Optional
import numpy as np

from src.strength.strength_index import StrengthBaseline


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
class StrengthScore:
    score: float
    category: str
    power_index: float


class ScoreMapper:
    def __init__(self, mlp_model_path: Optional[str] = None, blend: float = 0.5):
        self.interpreter = _load_interpreter(mlp_model_path) if mlp_model_path else None
        self.blend = blend

    @staticmethod
    def _categorize(score: float) -> str:
        if score >= 8.5:
            return "Excellent"
        if score >= 6.5:
            return "Good"
        if score >= 4.5:
            return "Average"
        return "Needs Improvement"

    def _mlp_predict(self, features: np.ndarray) -> float:
        assert self.interpreter is not None
        input_details = self.interpreter.get_input_details()[0]
        output_details = self.interpreter.get_output_details()[0]
        data = np.expand_dims(features.astype(np.float32), axis=0)
        self.interpreter.set_tensor(input_details["index"], data)
        self.interpreter.invoke()
        pred = self.interpreter.get_tensor(output_details["index"]).flatten()[0]
        return float(pred)

    def map_score(self, baseline: StrengthBaseline, features: Optional[np.ndarray] = None) -> StrengthScore:
        baseline_score = float(np.clip(5.0 + 1.5 * baseline.normalized_index, 0.0, 10.0))
        final_score = baseline_score
        if self.interpreter is not None and features is not None:
            mlp_score = self._mlp_predict(features)
            final_score = float(np.clip(self.blend * mlp_score + (1 - self.blend) * baseline_score, 0.0, 10.0))
        category = self._categorize(final_score)
        return StrengthScore(score=final_score, category=category, power_index=baseline.power_index)
