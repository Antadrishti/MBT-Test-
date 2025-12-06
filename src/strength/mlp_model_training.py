import argparse
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
import tensorflow as tf


def build_model(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="linear"),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def representative_dataset(features: np.ndarray) -> Iterable[np.ndarray]:
    for i in range(min(len(features), 100)):
        yield [np.expand_dims(features[i].astype(np.float32), axis=0)]


def train(args: argparse.Namespace):
    df = pd.read_csv(args.data_csv)
    if args.target_column not in df.columns:
        raise ValueError(f"Target column '{args.target_column}' not found in {args.data_csv}")
    y = df[args.target_column].astype(np.float32).values
    X = df.drop(columns=[args.target_column]).astype(np.float32).values
    model = build_model(X.shape[1])

    history = model.fit(
        X,
        y,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
    )
    print("Training complete. Last val_mae:", history.history["val_mae"][-1])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_model_path = output_dir / "strength_mlp_saved_model"
    model.save(saved_model_path)

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_path))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(X)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()

    tflite_path = output_dir / args.tflite_name
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"Exported quantized TFLite model to {tflite_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train strength MLP and export to TFLite.")
    parser.add_argument("--data-csv", required=True, help="Path to CSV with features and target column.")
    parser.add_argument("--target-column", default="strength_score", help="Column name for regression target.")
    parser.add_argument("--output-dir", default="models/strength_regressor", help="Directory to save outputs.")
    parser.add_argument("--tflite-name", default="strength_mlp.tflite", help="Filename for exported TFLite model.")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
