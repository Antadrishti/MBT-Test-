from src.strength.score_mapper import ScoreMapper
from src.strength.strength_index import StrengthBaseline


def test_score_mapper_baseline_only():
    baseline = StrengthBaseline(distance_m=5.0, power_index=1.0, normalized_index=0.0)
    mapper = ScoreMapper(mlp_model_path=None)
    strength = mapper.map_score(baseline, features=None)
    assert 0.0 <= strength.score <= 10.0
    assert strength.category == "Average"
