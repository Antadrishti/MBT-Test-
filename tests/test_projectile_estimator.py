from pytest import approx

from src.ball.ball_tracker import TrackedBall
from src.ball.ball_trajectory import TrajectorySummary
from src.physics.projectile_estimator import estimate_projectile_metrics
from src.preprocessing.calibration import compute_pixels_per_meter


def test_projectile_estimator_with_calibration():
    trajectory = TrajectorySummary(
        release_frame=0,
        landing_frame=2,
        flight_positions=[
            TrackedBall(frame_index=0, center=(0.0, 0.0), score=1.0),
            TrackedBall(frame_index=1, center=(10.0, -5.0), score=1.0),
            TrackedBall(frame_index=2, center=(20.0, -10.0), score=1.0),
        ],
    )
    calibration = compute_pixels_per_meter({"0m": 0.0, "10m": 100.0})
    estimate = estimate_projectile_metrics(trajectory, fps=30.0, calibration=calibration)
    assert estimate.distance_m == approx(2.0, rel=1e-3)
    assert estimate.release_speed_mps > 0
    assert estimate.release_angle_deg < 0  # negative because y decreases upward
