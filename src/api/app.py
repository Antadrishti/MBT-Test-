import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.mobile.video_pipeline_mobile import parse_args, run_pipeline


class AnalysisRequest(BaseModel):
    video: str = Field(..., description="Path to the input video on disk.")
    pose_model: Optional[str] = Field(None, description="Path to pose TFLite model.")
    ball_model: Optional[str] = Field(None, description="Path to ball detector TFLite model.")
    strength_model: Optional[str] = Field(None, description="Path to strength regressor TFLite model.")
    object_weight: Optional[float] = Field(None, description="Weight of the thrown object (kg) for non-medicine balls.")
    athlete_id: str = Field("athlete-001", description="Athlete identifier.")
    athlete_age: int = Field(25, description="Athlete age in years.")
    athlete_sex: str = Field("M", description="Athlete sex (M/F).")
    athlete_mass: float = Field(75.0, description="Athlete mass in kilograms.")
    athlete_height: float = Field(1.78, description="Athlete height in meters.")
    ball_weight: float = Field(3.0, description="Medicine ball weight in kilograms.")
    target_fps: float = Field(24.0, description="Target FPS for frame extraction.")
    marker_0m: Optional[float] = Field(None, description="Pixel x-position for 0m calibration marker.")
    marker_10m: Optional[float] = Field(None, description="Pixel x-position for 10m calibration marker.")
    model_version: str = Field("v1.0.0", description="Model version tag for metadata.")


def _validate_path(path_str: Optional[str], name: str) -> Optional[str]:
    if path_str is None:
        return None
    path = Path(path_str)
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"{name} not found: {path}")
    return str(path)


def create_app(pipeline_runner: Callable = run_pipeline) -> FastAPI:
    app = FastAPI(
        title="Medicine Ball Throw API",
        description="Swagger UI available at /docs. Submit an analyze request with either file uploads or file paths.",
        version="1.0.0",
    )

    @app.get("/health", tags=["system"])
    async def health():
        return {"status": "ok"}

    @app.post("/analyze", tags=["analysis"])
    async def analyze(request: AnalysisRequest):
        video_path = _validate_path(request.video, "Video")
        pose_path = _validate_path(request.pose_model, "Pose model") if request.pose_model else None
        ball_path = _validate_path(request.ball_model, "Ball model") if request.ball_model else None
        strength_path = (
            _validate_path(request.strength_model, "Strength model") if request.strength_model else None
        )

        args = parse_args([])
        args.video = video_path
        args.pose_model = pose_path
        args.ball_model = ball_path
        args.strength_model = strength_path
        args.athlete_id = request.athlete_id
        args.athlete_age = request.athlete_age
        args.athlete_sex = request.athlete_sex
        args.athlete_mass = request.athlete_mass
        args.athlete_height = request.athlete_height
        args.ball_weight = request.ball_weight
        args.object_weight = request.object_weight
        args.target_fps = request.target_fps
        args.marker_0m = request.marker_0m
        args.marker_10m = request.marker_10m
        args.model_version = request.model_version

        try:
            result = pipeline_runner(args, echo_json=False)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected runtime issues
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
        return result

    async def _persist_upload(upload: UploadFile, prefix: str) -> Path:
        suffix = Path(upload.filename or "").suffix or ".bin"
        with tempfile.NamedTemporaryFile(prefix=f"{prefix}_", suffix=suffix, delete=False) as tmp:
            upload.file.seek(0)
            shutil.copyfileobj(upload.file, tmp)
            return Path(tmp.name)

    @app.post("/analyze/upload", tags=["analysis"])
    async def analyze_upload(
        video: UploadFile = File(..., description="Video file to analyze (mp4/mov)."),
        pose_model: UploadFile | None = File(None, description="Pose TFLite model."),
        ball_model: UploadFile | None = File(None, description="Ball detector TFLite model."),
        strength_model: UploadFile | None = File(None, description="Strength regressor TFLite model."),
        object_weight: float | None = Form(None),
        athlete_id: str = Form("athlete-001"),
        athlete_age: int = Form(25),
        athlete_sex: str = Form("M"),
        athlete_mass: float = Form(75.0),
        athlete_height: float = Form(1.78),
        ball_weight: float = Form(3.0),
        target_fps: float = Form(24.0),
        marker_0m: float | None = Form(None),
        marker_10m: float | None = Form(None),
        model_version: str = Form("v1.0.0"),
    ):
        temp_paths: list[Path] = []
        try:
            video_path = await _persist_upload(video, "video")
            temp_paths.append(video_path)
            pose_path = await _persist_upload(pose_model, "pose") if pose_model else None
            ball_path = await _persist_upload(ball_model, "ball") if ball_model else None
            strength_path = await _persist_upload(strength_model, "strength") if strength_model else None
            temp_paths.extend([p for p in [pose_path, ball_path, strength_path] if p])

            args = parse_args([])
            args.video = str(video_path)
            args.pose_model = str(pose_path) if pose_path else None
            args.ball_model = str(ball_path) if ball_path else None
            args.strength_model = str(strength_path) if strength_path else None
            args.athlete_id = athlete_id
            args.athlete_age = athlete_age
            args.athlete_sex = athlete_sex
            args.athlete_mass = athlete_mass
            args.athlete_height = athlete_height
            args.ball_weight = ball_weight
            args.object_weight = object_weight
            args.target_fps = target_fps
            args.marker_0m = marker_0m
            args.marker_10m = marker_10m
            args.model_version = model_version

            return pipeline_runner(args, echo_json=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - runtime issues
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
        finally:
            for path in temp_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    return app


# Default ASGI app for uvicorn entrypoint
app = create_app()
