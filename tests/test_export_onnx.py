"""Tests for ``src.export_onnx`` — the train -> infer ONNX contract bridge.

Each test builds a fresh (untrained) model via ``build_dummy_model``, exports it, and verifies the
ONNX graph against the eval-mode torch model. Hermetic (CPU, no checkpoint, no dataset).

Temporal seq-axis note: ``verify_onnx_parity`` runs ORT at ``VERIFY_SEQ`` while the export bakes
``config.seq_len``. The temporal models bake the sequence axis as static (the Transformer reads
``inputs.shape[1]`` for its causal mask — a known limitation), so we build the temporal dummies
with ``seq_len == VERIFY_SEQ``. That keeps the baked seq satisfied while BATCH still varies
(export batch 1 -> verify batch 2), proving the batch axis is dynamic without asserting seq-dynamic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from src.contracts import (
    NUM_KEYPOINTS,
    ONNX_DYNAMIC_AXIS_BATCH,
    ONNX_DYNAMIC_AXIS_SEQ,
    ONNX_INPUT_NAME_CNN,
    ONNX_INPUT_NAME_TEMPORAL,
    ONNX_OUTPUT_NAME,
)
from src.export_onnx import (
    DEFAULT_PARITY_ATOL,
    VERIFY_BATCH,
    VERIFY_SEQ,
    build_dummy_model,
    export_to_onnx,
    verify_onnx_parity,
)
from src.models.base import ModelConfig

_TEMPORAL_NAMES = {"gru", "transformer"}


def _seq_len_for(model_name: str) -> int | None:
    """Match the temporal export seq to VERIFY_SEQ so only batch must be dynamic; None for CNN."""
    return VERIFY_SEQ if model_name in _TEMPORAL_NAMES else None


@pytest.mark.parametrize("model_name", ["cnn", "gru", "transformer"])
@pytest.mark.parametrize("coord_dim", [2, 3])
def test_export_and_parity(model_name: str, coord_dim: int, tmp_path: Path) -> None:
    """build_dummy_model -> export_to_onnx -> verify_onnx_parity passes within atol."""
    model, config = build_dummy_model(model_name, coord_dim, _seq_len_for(model_name))
    output_path = str(tmp_path / f"{model_name}.onnx")

    export_to_onnx(model, config, output_path)
    max_abs_diff = verify_onnx_parity(model, output_path, atol=DEFAULT_PARITY_ATOL)
    assert max_abs_diff < DEFAULT_PARITY_ATOL


@pytest.mark.parametrize("model_name", ["cnn", "gru", "transformer"])
@pytest.mark.parametrize("coord_dim", [2, 3])
def test_onnx_output_shape(model_name: str, coord_dim: int, tmp_path: Path) -> None:
    """ONNX output is ``[batch,21,D]`` (CNN) or ``[batch,seq,21,D]`` (temporal) at run time."""
    model, config = build_dummy_model(model_name, coord_dim, _seq_len_for(model_name))
    output_path = str(tmp_path / f"{model_name}.onnx")
    export_to_onnx(model, config, output_path)

    temporal = model_name in _TEMPORAL_NAMES
    if temporal:
        dummy = ort_input(VERIFY_BATCH, VERIFY_SEQ, config)
        input_name = ONNX_INPUT_NAME_TEMPORAL
    else:
        dummy = ort_input_cnn(VERIFY_BATCH, config)
        input_name = ONNX_INPUT_NAME_CNN

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    output = session.run([ONNX_OUTPUT_NAME], {input_name: dummy})[0]

    if temporal:
        assert tuple(output.shape) == (VERIFY_BATCH, VERIFY_SEQ, NUM_KEYPOINTS, coord_dim)
    else:
        assert tuple(output.shape) == (VERIFY_BATCH, NUM_KEYPOINTS, coord_dim)


def ort_input_cnn(batch: int, config: ModelConfig) -> np.ndarray:
    """Random ``[batch, C, S, S]`` float32 ndarray for a CNN ONNX session."""
    return np.random.rand(batch, config.in_channels, config.crop_size, config.crop_size).astype(
        np.float32
    )


def ort_input(batch: int, seq: int, config: ModelConfig) -> np.ndarray:
    """Random ``[batch, seq, C, S, S]`` float32 ndarray for a temporal ONNX session."""
    return np.random.rand(
        batch, seq, config.in_channels, config.crop_size, config.crop_size
    ).astype(np.float32)


@pytest.mark.parametrize("model_name", ["cnn", "gru", "transformer"])
def test_onnx_io_names_match_contract(model_name: str, tmp_path: Path) -> None:
    """Exported input/output node names equal the pinned contract names."""
    model, config = build_dummy_model(model_name, 2, _seq_len_for(model_name))
    output_path = str(tmp_path / f"{model_name}.onnx")
    export_to_onnx(model, config, output_path)

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in session.get_inputs()]
    output_names = [out.name for out in session.get_outputs()]

    expected_input = (
        ONNX_INPUT_NAME_TEMPORAL if model_name in _TEMPORAL_NAMES else ONNX_INPUT_NAME_CNN
    )
    assert input_names == [expected_input]
    assert output_names == [ONNX_OUTPUT_NAME]


@pytest.mark.parametrize("model_name", ["cnn", "gru", "transformer"])
def test_onnx_batch_axis_is_dynamic(model_name: str, tmp_path: Path) -> None:
    """The batch axis (dim 0) is exported as the named dynamic axis ``batch`` on input and output.

    For temporal models the seq axis is baked static (known limitation) — only batch is checked.
    """
    model, config = build_dummy_model(model_name, 2, _seq_len_for(model_name))
    output_path = str(tmp_path / f"{model_name}.onnx")
    export_to_onnx(model, config, output_path)

    graph = onnx.load(output_path).graph
    input_dim0 = graph.input[0].type.tensor_type.shape.dim[0]
    output_dim0 = graph.output[0].type.tensor_type.shape.dim[0]

    # A named dynamic axis surfaces as ``dim_param`` (the string), not ``dim_value`` (a fixed int).
    assert input_dim0.dim_param == ONNX_DYNAMIC_AXIS_BATCH
    assert output_dim0.dim_param == ONNX_DYNAMIC_AXIS_BATCH


def test_temporal_seq_axis_dynamic_param_is_declared() -> None:
    """The export contract names ``seq`` as the temporal dynamic axis param (declared in contracts).

    The export call passes ``seq`` as a dynamic-axis name; whether the runtime graph honors it for
    temporal models is the documented limitation, so we assert only that the name is the contract
    constant (not a runtime-dynamic check).
    """
    assert ONNX_DYNAMIC_AXIS_SEQ == "seq"
