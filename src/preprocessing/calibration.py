from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class CalibrationResult:
    pixels_per_meter: float
    origin_px: float
    markers_px: Dict[str, float]

    def to_meters(self, pixel_x: float) -> float:
        return (pixel_x - self.origin_px) / self.pixels_per_meter


def compute_pixels_per_meter(markers_px: Dict[str, float]) -> CalibrationResult:
    """
    Compute calibration from marker positions along the throw direction.

    Args:
        markers_px: Mapping of marker labels to pixel x-positions (e.g., {"0m": 120, "10m": 420}).
    """
    if "0m" not in markers_px or "10m" not in markers_px:
        raise ValueError("markers_px must include '0m' and '10m' keys")
    origin_px = float(markers_px["0m"])
    ten_px = float(markers_px["10m"])
    span = ten_px - origin_px
    if span == 0:
        raise ValueError("Invalid marker positions: zero pixel span between 0m and 10m")
    ppm = span / 10.0
    logger.info("Calibration pixels_per_meter=%.3f (span %.2f px)", ppm, span)
    return CalibrationResult(pixels_per_meter=ppm, origin_px=origin_px, markers_px=markers_px)


def estimate_distance(
    ball_landing_x: float, calibration: CalibrationResult, marker_floor_y: float | None = None
) -> float:
    """
    Convert landing pixel position to meters using a calibration result.
    marker_floor_y is accepted for future 2D → 3D extensions.
    """
    distance_m = calibration.to_meters(ball_landing_x)
    logger.info("Estimated distance: %.3fm from landing_x %.2f", distance_m, ball_landing_x)
    return distance_m


def auto_calibrate_from_markers(marker_positions: Dict[str, Tuple[float, float]]) -> CalibrationResult:
    """
    Convenience helper to calibrate from detected marker (x, y) coordinates.
    Only x-positions are used for 1D throw distance.
    """
    markers_px = {label: pos[0] for label, pos in marker_positions.items()}
    return compute_pixels_per_meter(markers_px)
