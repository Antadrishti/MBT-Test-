from typing import List, Sequence
import numpy as np

try:
    from scipy.signal import savgol_filter
except Exception:  # pragma: no cover - scipy may be unavailable
    savgol_filter = None


def exponential_moving_average(values: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    """Compute an EMA over the last dimension."""
    if values.size == 0:
        return values
    smoothed = np.empty_like(values, dtype=np.float32)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = alpha * values[i] + (1 - alpha) * smoothed[i - 1]
    return smoothed


def savitzky_smooth(values: np.ndarray, window: int = 5, poly: int = 2) -> np.ndarray:
    """Apply Savitzky–Golay smoothing when SciPy is available."""
    if savgol_filter is None or len(values) < window:
        return values
    window = window if window % 2 == 1 else window + 1
    return savgol_filter(values, window_length=window, polyorder=poly, axis=0)


def smooth_keypoints(keypoints: Sequence[Sequence[float]], method: str = "ema") -> np.ndarray:
    """Smooth a sequence of (x, y, score) keypoints."""
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return arr
    if method == "savgol":
        return savitzky_smooth(arr)
    return exponential_moving_average(arr)


def smooth_ball_positions(positions: List[np.ndarray], alpha: float = 0.3) -> List[np.ndarray]:
    """Smooth ball centers across frames."""
    if not positions:
        return positions
    pts = np.asarray(positions, dtype=np.float32)
    smoothed = exponential_moving_average(pts, alpha=alpha)
    return [p for p in smoothed]
