from pathlib import Path
from typing import Callable, Iterable
import tensorflow as tf


def export_quantized_tflite(
    saved_model_dir: str,
    output_path: str,
    representative_dataset: Callable[[], Iterable] | None = None,
    int8: bool = True,
) -> str:
    """
    Export a SavedModel to quantized TFLite.

    Args:
        saved_model_dir: Path to the SavedModel directory.
        output_path: Destination .tflite path.
        representative_dataset: Optional generator for post-training quantization.
        int8: Export int8 model when True, otherwise float.
    """
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    if representative_dataset:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
    if int8:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_model)
    return str(out_path)
