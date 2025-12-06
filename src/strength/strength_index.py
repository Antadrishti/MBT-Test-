from dataclasses import dataclass


@dataclass
class StrengthBaseline:
    distance_m: float
    power_index: float
    normalized_index: float


def compute_power_index(distance_m: float, ball_weight: float, athlete_mass: float) -> float:
    return (distance_m * ball_weight) / max(athlete_mass, 1e-6)


def normalize_power_index(power_index: float, population_mean: float = 1.0, population_std: float = 0.25) -> float:
    return (power_index - population_mean) / max(population_std, 1e-6)


def compute_baseline(distance_m: float, ball_weight: float, athlete_mass: float) -> StrengthBaseline:
    power_index = compute_power_index(distance_m, ball_weight, athlete_mass)
    normalized = normalize_power_index(power_index)
    return StrengthBaseline(distance_m=distance_m, power_index=power_index, normalized_index=normalized)
