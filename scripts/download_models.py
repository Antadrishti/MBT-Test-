import argparse
import urllib.request
from pathlib import Path

MODELS = {
    "movenet_lightning": "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/3?lite-format=tflite",
    "movenet_thunder": "https://tfhub.dev/google/lite-model/movenet/singlepose/thunder/3?lite-format=tflite",
}


def download_model(name: str, dest: Path) -> Path:
    url = MODELS[name]
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} from {url}")
    urllib.request.urlretrieve(url, dest)  # nosec - trusted TFHub URLs
    print(f"Saved to {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description="Download pre-trained TFLite models (MoveNet).")
    parser.add_argument("--name", choices=list(MODELS.keys()), default="movenet_lightning")
    parser.add_argument(
        "--output",
        default="models/pose/movenet.tflite",
        help="Destination file path for the downloaded model.",
    )
    args = parser.parse_args()
    download_model(args.name, Path(args.output))


if __name__ == "__main__":
    main()
