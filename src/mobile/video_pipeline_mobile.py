import argparse
import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

from src.ball.ball_detector_tflite import BallDetector
from src.ball.ball_tracker import track_sequence
from src.ball.ball_trajectory import identify_key_frames
from src.physics.projectile_estimator import estimate_projectile_metrics
from src.pose.pose_inference import PoseEstimator
from src.preprocessing.calibration import CalibrationResult, compute_pixels_per_meter
from src.preprocessing.frame_extractor import FrameExtractor
from src.strength.feature_builder import FeatureBuilder
from src.strength.score_mapper import ScoreMapper
from src.strength.strength_index import compute_baseline
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _resolve_default_pose_model() -> Optional[str]:
    """Return the default pose model path if present on disk."""
    candidate = Path("models/pose/movenet.tflite")
    if candidate.exists():
        logger.info("Using default pose model at %s", candidate)
        return str(candidate)
    return None


def _maybe_calibrate(marker_0m: Optional[float], marker_10m: Optional[float]) -> Optional[CalibrationResult]:
    if marker_0m is None or marker_10m is None:
        return None
    if abs(marker_10m - marker_0m) < 1e-6:
        logger.warning("Skipping calibration: markers have zero span (marker_0m=%s, marker_10m=%s)", marker_0m, marker_10m)
        return None
    try:
        return compute_pixels_per_meter({"0m": marker_0m, "10m": marker_10m})
    except ValueError as exc:
        logger.warning("Skipping calibration due to error: %s", exc)
        return None


def _validate_signal(
    detections: Sequence,
    tracked,
    projectile,
    min_detections: int = 3,
    min_distance: float = 0.1,
    min_speed: float = 0.5,
) -> None:
    detection_count = sum(1 for d in detections if d is not None)
    if detection_count < min_detections:
        raise ValueError("No ball detected in the video; ensure the ball is visible and contrasting.")
    if len(tracked) < min_detections:
        raise ValueError("Insufficient ball trajectory to estimate release and landing.")
    if projectile.distance_m <= min_distance and projectile.release_speed_mps <= min_speed:
        raise ValueError("Insufficient motion detected; verify the video contains a valid throw.")
    if projectile.distance_m < 0:
        raise ValueError("Invalid trajectory: negative distance detected.")
    if projectile.distance_m > 30.0 or projectile.release_speed_mps > 25.0:
        raise ValueError(
            "Unrealistic throw metrics detected (distance/speed too high); check calibration markers and video quality."
        )


def _motion_from_pose(pose_outputs, fps: float) -> Tuple[float, float]:
    """
    Approximate motion metrics from pose keypoints (centroid of visible keypoints).
    Returns (max_speed_px_per_s, path_length_px).
    """
    if not pose_outputs:
        return 0.0, 0.0

    def centroid(kps):
        if not kps:
            return None
        xs = [float(kp["x"]) for kp in kps if "x" in kp and "y" in kp]
        ys = [float(kp["y"]) for kp in kps if "x" in kp and "y" in kp]
        if not xs or not ys:
            return None
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    points = []
    for out in pose_outputs:
        pt = centroid(out.keypoints)
        if pt:
            points.append(pt)
    if len(points) < 2:
        return 0.0, 0.0

    dt = 1.0 / max(fps, 1e-6)
    max_speed = 0.0
    path = 0.0
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        dist = (dx**2 + dy**2) ** 0.5
        path += dist
        speed = dist / dt
        max_speed = max(max_speed, speed)
    return max_speed, path


def _motion_strength_score(max_speed_pxps: float, path_px: float, object_weight: float, athlete_mass: float) -> dict:
    """
    Motion-only fallback strength estimate (no calibrated distance).
    Uses normalized centroid speed and object weight to derive a 0–10 score.
    """
    # Normalize speed against a modest baseline (500 px/s) and amplify by object weight vs athlete mass.
    relative_speed = max_speed_pxps / 500.0
    weight_factor = (object_weight / max(athlete_mass, 1e-6)) * 75.0
    intensity = relative_speed * weight_factor
    score = max(0.0, min(intensity * 2.0, 10.0))
    category = "Excellent" if score >= 8.5 else "Good" if score >= 6.5 else "Average" if score >= 4.5 else "Needs Improvement"
    details = {"max_wrist_speed_pxps": max_speed_pxps, "path_px": path_px}
    if max_speed_pxps <= 0.0:
        details["note"] = "Insufficient motion detected; score clamped to 0."
    return {"score": score, "category": category, "power_index": intensity, "details": details}


def run_pipeline(args: argparse.Namespace, echo_json: bool = True):
    if not args.video:
        raise ValueError("Video path is required for analysis")
    extractor = FrameExtractor(target_size=(256, 256), target_fps=args.target_fps)
    video = extractor.extract(args.video, convert_rgb=True)

    pose_model_path = args.pose_model or _resolve_default_pose_model()
    pose_estimator = PoseEstimator(pose_model_path, input_size=(192, 192)) if pose_model_path else None
    ball_detector = BallDetector(args.ball_model)

    pose_outputs = []
    detections = []
    for idx, frame in enumerate(video.frames):
        if pose_estimator:
            pose_outputs.append(pose_estimator.infer(frame, idx))
        detections.append(ball_detector.detect(frame, idx))

    keypoint_frames = sum(1 for o in pose_outputs if o.keypoints)

    tracked = track_sequence(detections, total_frames=len(video.frames))
    trajectory = identify_key_frames(tracked)

    calibration = _maybe_calibrate(args.marker_0m, args.marker_10m) if args.marker_0m and args.marker_10m else None
    projectile = estimate_projectile_metrics(trajectory, fps=video.fps, calibration=calibration) if calibration else None
    use_projectile = projectile is not None
    if projectile:
        try:
            _validate_signal(detections, tracked, projectile)
        except ValueError as exc:
            logger.warning("Falling back to motion-only scoring: %s", exc)
            use_projectile = False

    object_weight = args.object_weight if args.object_weight is not None else args.ball_weight

    if use_projectile and projectile:
        baseline = compute_baseline(
            distance_m=projectile.distance_m,
            ball_weight=object_weight,
            athlete_mass=args.athlete_mass,
        )

        feature_builder = FeatureBuilder(include_pose=False)
        features = feature_builder.build_features(
            projectile.distance_m,
            projectile.release_speed_mps,
            projectile.release_angle_deg,
            athlete_age=args.athlete_age,
            athlete_sex=args.athlete_sex,
            athlete_mass=args.athlete_mass,
            athlete_height=args.athlete_height,
            ball_weight=object_weight,
            pose_metrics=None,
        )

        score_mapper = ScoreMapper(args.strength_model, blend=0.5 if args.strength_model else 0.0)
        strength = score_mapper.map_score(baseline, features if args.strength_model else None)
        throw_metrics = {
            "distance_m": projectile.distance_m,
            "release_angle_deg": projectile.release_angle_deg,
            "release_speed_mps": projectile.release_speed_mps,
        }
        analysis_mode = "ball_trajectory"
    else:
        if pose_estimator is None:
            raise ValueError(
                "Pose model is required for motion-based scoring. Upload a pose_model TFLite file "
                "or provide a ball_model with calibration markers."
            )
        if keypoint_frames < 2:
            raise ValueError(
                "Pose keypoints were not detected in the video. Ensure the subject is visible, well-lit, "
                "and a pose_model TFLite file is provided."
            )
        max_speed_pxps, path_px = _motion_from_pose(pose_outputs, video.fps)
        if max_speed_pxps <= 0.0:
            raise ValueError(
                "Insufficient motion detected from pose keypoints. Ensure the throw is visible and well-lit."
            )
        strength = _motion_strength_score(max_speed_pxps, path_px, object_weight, args.athlete_mass)
        throw_metrics = {
            "distance_m": 0.0,
            "release_angle_deg": 0.0,
            "release_speed_mps": 0.0,
            "motion_path_px": path_px,
            "max_wrist_speed_pxps": max_speed_pxps,
        }
        analysis_mode = "motion_only"

    result = {
        "success": True,
        "athlete_id": args.athlete_id,
        "ball_weight": object_weight,
        "throw_metrics": throw_metrics,
        "strength": {
            "score": strength.score if hasattr(strength, "score") else strength["score"],
            "category": strength.category if hasattr(strength, "category") else strength["category"],
            "power_index": strength.power_index if hasattr(strength, "power_index") else strength["power_index"],
            **({"details": strength.get("details")} if isinstance(strength, dict) and "details" in strength else {}),
        },
        "metadata": {
            "video_fps": video.fps,
            "model_version": args.model_version,
            "device": "mobile_cpu",
            "analysis_mode": analysis_mode,
        },
    }
    if echo_json:
        print(json.dumps(result, indent=2))
    return result


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-device video pipeline for medicine ball throw analysis.")
    parser.add_argument("--video", required=False, default=None, help="Path to video file.")
    parser.add_argument("--pose-model", default=None, help="Path to pose TFLite model.")
    parser.add_argument("--ball-model", default=None, help="Path to ball detector TFLite model.")
    parser.add_argument("--strength-model", default=None, help="Path to strength regressor TFLite model.")
    parser.add_argument("--object-weight", type=float, default=None, help="Weight of thrown object in kg (fallback when not a medicine ball).")
    parser.add_argument("--athlete-id", default="athlete-001")
    parser.add_argument("--athlete-age", type=int, default=25)
    parser.add_argument("--athlete-sex", default="M")
    parser.add_argument("--athlete-mass", type=float, default=75.0)
    parser.add_argument("--athlete-height", type=float, default=1.78)
    parser.add_argument("--ball-weight", type=float, default=3.0)
    parser.add_argument("--target-fps", type=float, default=24.0)
    parser.add_argument("--marker-0m", type=float, default=None, help="Pixel x-position for 0m marker.")
    parser.add_argument("--marker-10m", type=float, default=None, help="Pixel x-position for 10m marker.")
    parser.add_argument("--model-version", default="v1.0.0")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_pipeline(parse_args(), echo_json=True)
