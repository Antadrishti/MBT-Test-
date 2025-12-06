from typing import Dict, List, Optional
import numpy as np


class FeatureBuilder:
    def __init__(self, include_pose: bool = False):
        self.include_pose = include_pose

    def build_features(
        self,
        distance_m: float,
        release_speed: float,
        release_angle: float,
        athlete_age: int,
        athlete_sex: str,
        athlete_mass: float,
        athlete_height: float,
        ball_weight: float,
        pose_metrics: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        base: List[float] = [
            distance_m,
            release_speed,
            release_angle,
            float(athlete_age),
            1.0 if athlete_sex.upper().startswith("M") else 0.0,
            athlete_mass,
            athlete_height,
            ball_weight,
        ]
        if self.include_pose and pose_metrics:
            for key in sorted(pose_metrics.keys()):
                base.append(float(pose_metrics[key]))
        return np.asarray(base, dtype=np.float32)
