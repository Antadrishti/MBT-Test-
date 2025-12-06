from fastapi.testclient import TestClient

from src.api.app import create_app


def stub_runner(args, echo_json=True):
    return {
        "success": True,
        "athlete_id": args.athlete_id,
        "ball_weight": args.ball_weight,
        "throw_metrics": {"distance_m": 1.0, "release_angle_deg": 30.0, "release_speed_mps": 5.0},
        "strength": {"score": 7.5, "category": "Good", "power_index": 0.8},
        "metadata": {"video_fps": args.target_fps, "model_version": args.model_version, "device": "test"},
    }


def test_analyze_endpoint_with_stub(tmp_path):
    app = create_app(pipeline_runner=stub_runner)
    client = TestClient(app)

    video_path = tmp_path / "vid.mp4"
    video_path.write_bytes(b"dummy")

    payload = {
        "video": str(video_path),
        "athlete_id": "ath-123",
        "athlete_age": 20,
        "athlete_sex": "F",
        "athlete_mass": 60,
        "athlete_height": 1.65,
        "ball_weight": 3.0,
        "model_version": "test",
    }

    resp = client.post("/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["athlete_id"] == payload["athlete_id"]
    assert data["ball_weight"] == payload["ball_weight"]
    assert data["strength"]["category"] == "Good"


def test_analyze_upload_endpoint(tmp_path):
    app = create_app(pipeline_runner=stub_runner)
    client = TestClient(app)

    video_bytes = b"fake video bytes"
    files = {
        "video": ("vid.mp4", video_bytes, "video/mp4"),
    }
    form = {
        "athlete_id": "ath-upload",
        "athlete_age": "22",
        "athlete_sex": "M",
        "athlete_mass": "70",
        "athlete_height": "1.80",
        "ball_weight": "3.0",
        "model_version": "upload-test",
    }

    resp = client.post("/analyze/upload", files=files, data=form)
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["athlete_id"] == "ath-upload"
    assert data["strength"]["category"] == "Good"
