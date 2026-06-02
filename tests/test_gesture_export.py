"""Tests for the gesture-classifier ONNX export path in ``src.export_onnx``.

Hermetic (CPU, no checkpoint, no dataset): each test builds a fresh (untrained) ``gesture_cnn`` via
the model factory, exports it through :func:`src.export_onnx.export_gesture_to_onnx`, and verifies
the ONNX graph against the eval-mode torch model. The gesture graph contract is a single-crop
classifier — input ``hand_crop`` ``[B, C, H, W]`` -> output ``gesture_logits``
``[B, NUM_GESTURE_CLASSES]`` with a dynamic batch axis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

import src.models.gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)
from src.contracts import (
    NUM_GESTURE_CLASSES,
    ONNX_DYNAMIC_AXIS_BATCH,
    ONNX_INPUT_NAME_GESTURE,
    ONNX_OUTPUT_NAME_GESTURE,
)
from src.export_onnx import (
    DEFAULT_PARITY_ATOL,
    GESTURE_MODEL_NAME,
    VERIFY_BATCH,
    export_gesture_to_onnx,
    verify_gesture_onnx_parity,
)
from src.models.base import ModelConfig, build_model

# A non-1 batch (matching the verifier's VERIFY_BATCH) proves the exported batch axis is dynamic.
_RUNTIME_BATCH: int = VERIFY_BATCH


def _ort_input(batch: int, config: ModelConfig) -> np.ndarray:
    """Random ``[batch, C, S, S]`` float32 ndarray for a gesture ONNX session."""
    return np.random.rand(
        batch, config.in_channels, config.crop_size, config.crop_size
    ).astype(np.float32)


def test_gesture_export_and_parity(tmp_path: Path) -> None:
    """build_model -> export_gesture_to_onnx -> verify_gesture_onnx_parity passes within atol."""
    config = ModelConfig()
    model = build_model(GESTURE_MODEL_NAME, config)
    output_path = str(tmp_path / "gesture.onnx")

    export_gesture_to_onnx(model, config, output_path)
    max_abs_diff = verify_gesture_onnx_parity(model, output_path, atol=DEFAULT_PARITY_ATOL)
    assert max_abs_diff < DEFAULT_PARITY_ATOL


def test_gesture_onnx_output_shape(tmp_path: Path) -> None:
    """ONNX output is ``[batch, NUM_GESTURE_CLASSES]`` at run time for a non-unit batch."""
    config = ModelConfig()
    model = build_model(GESTURE_MODEL_NAME, config)
    output_path = str(tmp_path / "gesture.onnx")
    export_gesture_to_onnx(model, config, output_path)

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    dummy = _ort_input(_RUNTIME_BATCH, config)
    output = session.run([ONNX_OUTPUT_NAME_GESTURE], {ONNX_INPUT_NAME_GESTURE: dummy})[0]

    assert tuple(output.shape) == (_RUNTIME_BATCH, NUM_GESTURE_CLASSES)


def test_gesture_onnx_io_names_match_contract(tmp_path: Path) -> None:
    """Exported input/output node names equal the pinned gesture contract names."""
    config = ModelConfig()
    model = build_model(GESTURE_MODEL_NAME, config)
    output_path = str(tmp_path / "gesture.onnx")
    export_gesture_to_onnx(model, config, output_path)

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in session.get_inputs()]
    output_names = [out.name for out in session.get_outputs()]

    assert input_names == [ONNX_INPUT_NAME_GESTURE]
    assert output_names == [ONNX_OUTPUT_NAME_GESTURE]


def test_gesture_onnx_batch_axis_is_dynamic(tmp_path: Path) -> None:
    """The batch axis (dim 0) is the named dynamic axis ``batch`` on input and output."""
    config = ModelConfig()
    model = build_model(GESTURE_MODEL_NAME, config)
    output_path = str(tmp_path / "gesture.onnx")
    export_gesture_to_onnx(model, config, output_path)

    graph = onnx.load(output_path).graph
    input_dim0 = graph.input[0].type.tensor_type.shape.dim[0]
    output_dim0 = graph.output[0].type.tensor_type.shape.dim[0]

    # A named dynamic axis surfaces as ``dim_param`` (the string), not ``dim_value`` (a fixed int).
    assert input_dim0.dim_param == ONNX_DYNAMIC_AXIS_BATCH
    assert output_dim0.dim_param == ONNX_DYNAMIC_AXIS_BATCH
