from dataclasses import dataclass
from typing import Optional
import math
import numpy as np

from src.preprocessing.calibration import CalibrationResult, estimate_distance


@dataclass
class ProjectileEstimate:
    distance_m: float
    release_speed_mps: float
    release_angle_deg: float


def _pixel_to_meters(value: float, calibration: Optional[CalibrationResult]) -> float:
    if calibration is None:
        return value
    return value / calibration.pixels_per_meter


def estimate_projectile_metrics(trajectory, fps: float, calibration: Optional[CalibrationResult]) -> ProjectileEstimate:
    """
    Estimate release speed, angle, and distance from a tracked trajectory.

    Args:
        trajectory: TrajectorySummary with flight_positions.
        fps: Frames per second of the processed video.
        calibration: Optional calibration for pixel→meter conversion.
    """
    flight_positions = trajectory.flight_positions
    if len(flight_positions) < 2:
        return ProjectileEstimate(distance_m=0.0, release_speed_mps=0.0, release_angle_deg=0.0)

    coords = np.array([p.center for p in flight_positions], dtype=np.float32)
    delta = coords[1] - coords[0]
    dt = 1.0 / max(fps, 1e-6)
    vx = _pixel_to_meters(delta[0], calibration) / dt
    vy = _pixel_to_meters(delta[1], calibration) / dt
    release_speed = float(math.hypot(vx, vy))
    release_angle = float(math.degrees(math.atan2(vy, vx + 1e-6)))

    landing_x = flight_positions[-1].center[0]
    distance_m = (
        estimate_distance(landing_x, calibration) if calibration else float(landing_x - coords[0][0])
    )
    return ProjectileEstimate(
        distance_m=distance_m, release_speed_mps=release_speed, release_angle_deg=release_angle
    )
