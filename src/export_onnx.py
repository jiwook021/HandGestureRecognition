"""Export a trained PyTorch hand-pose checkpoint to ONNX matching the pinned contract.

This is the contract bridge to ``handgesture-infer``'s ONNX-Runtime pose worker. The exported
graph must use the exact input/output names, opset, and *named dynamic axes* defined in
:mod:`src.contracts` so the C++/Python ORT session can feed arbitrary batch (all models) and
sequence lengths (temporal models) at runtime.

CLI::

    python -m src.export_onnx --model cnn \
        --checkpoint checkpoints/cnn/model.pt --output checkpoints/cnn/model.onnx

The module also exposes three reusable entry points:

* :func:`build_dummy_model` — build an UNtrained model + config without a checkpoint (so the ONNX
  parity test can exercise export end-to-end without training first).
* :func:`export_to_onnx` — export any built model to a ``.onnx`` file with the contract axes.
* :func:`verify_onnx_parity` — round-trip parity check (torch vs ONNX Runtime) on a batch/seq that
  differs from the export dummy, which proves the dynamic axes are genuinely dynamic.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import cast

import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor, nn

# Import the three model modules for their side effect: populating MODEL_REGISTRY via @register.
import src.models.cnn
import src.models.gru
import src.models.transformer  # noqa: F401
from src.contracts import (
    NUM_DYNAMIC_GESTURE_CLASSES,
    NUM_GESTURE_CLASSES,
    NUM_KEYPOINTS,
    NUM_TWO_HAND_INTERACTION_CLASSES,
    ONNX_DYNAMIC_AXIS_BATCH,
    ONNX_DYNAMIC_AXIS_SEQ,
    ONNX_INPUT_NAME_CNN,
    ONNX_INPUT_NAME_DYNAMIC,
    ONNX_INPUT_NAME_GESTURE,
    ONNX_INPUT_NAME_TEMPORAL,
    ONNX_INPUT_NAME_TWO_HAND,
    ONNX_OPSET,
    ONNX_OUTPUT_NAME,
    ONNX_OUTPUT_NAME_DYNAMIC,
    ONNX_OUTPUT_NAME_GESTURE,
    ONNX_OUTPUT_NAME_TWO_HAND,
    TWO_HAND_FEATURE_DIM,
)
from src.models.base import (
    IN_CHANNELS_RGB,
    BaseEstimator,
    KeypointHead,
    ModelConfig,
    build_model,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Export / verification constants (named — no bare literals in the body).                        #
# --------------------------------------------------------------------------------------------- #
DEFAULT_PARITY_ATOL: float = 1e-3

# The export dummy uses a single sample; the verifier deliberately uses *different* sizes so a
# baked (static) axis is rejected by ORT instead of silently passing a same-shape comparison.
EXPORT_DUMMY_BATCH: int = 1
EXPORT_DUMMY_SEQ: int = 2
VERIFY_BATCH: int = 2  # != EXPORT_DUMMY_BATCH -> proves the batch axis is dynamic
VERIFY_SEQ: int = 3  # != EXPORT_DUMMY_SEQ   -> proves the seq axis is dynamic (temporal)

# Checkpoint dict keys written by ``train.py`` (single source of truth for the serialized format).
# These MUST match ``train.py``'s ``CKPT_KEY_*`` constants: ``train.py`` saves the weights under
# ``"state_dict"`` and the config as a plain ``dataclasses.asdict(...)`` dict under ``"config"``.
CHECKPOINT_KEY_STATE: str = "state_dict"
CHECKPOINT_KEY_CONFIG: str = "config"
CHECKPOINT_KEY_MODEL: str = "model_name"

# Output-tensor rank landmarks (named so the shape assertions carry no bare literals).
CNN_OUTPUT_RANK: int = 3  # [batch, 21, D]
TEMPORAL_OUTPUT_RANK: int = 4  # [batch, seq, 21, D]
GESTURE_OUTPUT_RANK: int = 2  # [batch, num_gesture_classes]
DYNAMIC_OUTPUT_RANK: int = 2  # [batch, num_dynamic_gesture_classes]
TWO_HAND_OUTPUT_RANK: int = 2  # [batch, num_two_hand_interaction_classes]

# The dynamic-gesture keypoint-clip feature dim ([B, T, KEYPOINT_FEATURE_DIM] == [B, T, 42]).
KEYPOINT_FEATURE_DIM: int = NUM_KEYPOINTS * 2  # 21 keypoints * 2 coords
DEFAULT_DYNAMIC_SEQ_LEN: int = 16  # export-dummy clip length (the seq axis stays declared-dynamic)

# The gesture + dynamic-gesture names are appended so a single --model flag covers them alongside
# the keypoint estimators, but each routes through a separate (logits) export/verify path in main().
KEYPOINT_MODEL_NAMES: tuple[str, ...] = ("cnn", "gru", "transformer")
GESTURE_MODEL_NAME: str = "gesture_cnn"
DYNAMIC_MODEL_NAMES: tuple[str, ...] = ("dynamic_gru", "dynamic_transformer")
# The two-hand interaction classifiers share the dynamic keypoint-clip posture ([B, T, F] -> logits)
# but read a fused TWO_HAND_FEATURE_DIM (84 = 2 hands * 21 * 2) feature and emit 6 interaction
# logits; they route through their own export/verify path in main() like the dynamic models.
TWO_HAND_MODEL_NAMES: tuple[str, ...] = ("dynamic_gru_two_hand", "dynamic_transformer_two_hand")
MODEL_NAMES: tuple[str, ...] = (
    *KEYPOINT_MODEL_NAMES,
    GESTURE_MODEL_NAME,
    *DYNAMIC_MODEL_NAMES,
    *TWO_HAND_MODEL_NAMES,
)


def build_dummy_model(
    model_name: str,
    coord_dim: int,
    seq_len: int | None,
) -> tuple[BaseEstimator, ModelConfig]:
    """Build an UNtrained model and its config (no checkpoint needed).

    Used by the ONNX round-trip parity test to export a freshly-initialized model. ``seq_len`` only
    sizes the temporal dummy clip for export; the exported graph marks the time axis dynamic and
    never bakes this literal, so ``None`` falls back to the :class:`ModelConfig` default.

    Args:
        model_name: one of ``MODEL_NAMES`` (``"cnn"``/``"gru"``/``"transformer"``).
        coord_dim: keypoint coordinate dimension D (2 or 3).
        seq_len: clip length T for temporal models, or ``None`` to use the config default.

    Returns:
        ``(model, config)`` with the model already in ``eval()`` mode.

    Raises:
        KeyError: if ``model_name`` is not a registered model.
    """
    config_kwargs: dict[str, int] = {"coord_dim": coord_dim}
    if seq_len is not None:
        config_kwargs["seq_len"] = seq_len
    config = ModelConfig(**config_kwargs)
    model = build_model(model_name, config)
    model.eval()
    return model, config


def _build_dummy_input(config: ModelConfig, temporal: bool, batch: int, seq: int) -> Tensor:
    """Construct a random dummy input of the correct rank for ``config``'s model.

    CNN -> ``[batch, C, S, S]``; temporal -> ``[batch, seq, C, S, S]``. ``S`` is the contract
    crop size (``config.crop_size`` mirrors it).
    """
    if temporal:
        return torch.randn(
            batch, seq, config.in_channels, config.crop_size, config.crop_size
        )
    return torch.randn(batch, config.in_channels, config.crop_size, config.crop_size)


def _input_name(temporal: bool) -> str:
    """Contract input tensor name: ``hand_clip`` for temporal models, ``hand_crop`` otherwise."""
    return ONNX_INPUT_NAME_TEMPORAL if temporal else ONNX_INPUT_NAME_CNN


def _dynamic_axes(temporal: bool) -> dict[str, dict[int, str]]:
    """Named dynamic axes: batch (all models) plus seq (temporal) on both input and output.

    The batch axis is dynamic for every model; the sequence axis is additionally dynamic for the
    temporal models on the (rank-5) input and the (rank-4) output.
    """
    input_axes: dict[int, str] = {0: ONNX_DYNAMIC_AXIS_BATCH}
    output_axes: dict[int, str] = {0: ONNX_DYNAMIC_AXIS_BATCH}
    if temporal:
        input_axes[1] = ONNX_DYNAMIC_AXIS_SEQ
        output_axes[1] = ONNX_DYNAMIC_AXIS_SEQ
    return {_input_name(temporal): input_axes, ONNX_OUTPUT_NAME: output_axes}


def export_to_onnx(model: BaseEstimator, config: ModelConfig, output_path: str) -> None:
    """Export ``model`` to an ONNX graph at ``output_path`` matching the pinned contract.

    Writes a graph with the contract input/output names, opset :data:`ONNX_OPSET`, constant
    folding, and named dynamic axes (batch for all, seq for temporal). ``dynamo=False`` selects the
    legacy TorchScript exporter, which honors ``dynamic_axes`` (the torch 2.9 dynamo exporter
    ignores it in favor of ``dynamic_shapes``).

    Args:
        model: a built :class:`BaseEstimator` (its ``temporal`` flag selects input rank/names).
        config: the model's frozen config (provides channels, crop size, dummy seq length).
        output_path: filesystem path for the exported ``.onnx`` file.
    """
    temporal = bool(model.temporal)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy = _build_dummy_input(
        config, temporal, batch=EXPORT_DUMMY_BATCH, seq=config.seq_len
    )

    logger.info(
        "exporting %s model -> %s (opset %d, temporal=%s)",
        type(model).__name__,
        destination,
        ONNX_OPSET,
        temporal,
    )
    # Disable the fused multi-head-attention fast path during export only: the fused kernel traces
    # to ``aten::_transformer_encoder_layer_fwd``, which the TorchScript ONNX exporter cannot lower.
    # Forcing the unfused path makes the Transformer encoder export through standard attention ops.
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model,
                dummy,
                str(destination),
                opset_version=ONNX_OPSET,
                input_names=[_input_name(temporal)],
                output_names=[ONNX_OUTPUT_NAME],
                dynamic_axes=_dynamic_axes(temporal),
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
    logger.info("wrote ONNX graph: %s", destination)


def _expected_output_shape(
    temporal: bool, batch: int, seq: int, coord_dim: int
) -> tuple[int, ...]:
    """Expected ONNX output: ``[batch, 21, D]`` (CNN) or ``[batch, seq, 21, D]`` (temporal)."""
    if temporal:
        return (batch, seq, NUM_KEYPOINTS, coord_dim)
    return (batch, NUM_KEYPOINTS, coord_dim)


def verify_onnx_parity(model: BaseEstimator, onnx_path: str, atol: float) -> float:
    """Assert the exported ONNX graph matches the torch model on a *differently-sized* input.

    Runs the torch model and an :class:`onnxruntime.InferenceSession` on the SAME random input,
    sized with a batch (and, for temporal models, a sequence) that differs from the export dummy.
    A static/baked axis would make ORT reject this shape, so a passing run proves the dynamic axes
    are genuinely dynamic. Also checks the output rank/shape equals ``[batch, 21, D]`` (CNN) or
    ``[batch, seq, 21, D]`` (temporal).

    Args:
        model: the SAME torch model that was exported (kept in ``eval`` mode here).
        onnx_path: path to the exported ``.onnx`` file.
        atol: maximum allowed absolute difference between torch and ORT outputs.

    Returns:
        The observed maximum absolute difference (for logging/inspection).

    Raises:
        ValueError: if the output shape/rank is wrong or parity exceeds ``atol``.
    """
    temporal = bool(model.temporal)
    coord_dim = _infer_coord_dim(model)
    config = _config_of(model)

    dummy = _build_dummy_input(config, temporal, batch=VERIFY_BATCH, seq=VERIFY_SEQ)

    model.eval()
    with torch.inference_mode():
        torch_output = model(dummy).cpu().numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {_input_name(temporal): dummy.cpu().numpy().astype(np.float32)}
    try:
        ort_output = cast(np.ndarray, session.run([ONNX_OUTPUT_NAME], ort_inputs)[0])
    except ort.capi.onnxruntime_pybind11_state.RuntimeException as exc:
        # ORT rejecting the verify-time shape means a dynamic axis got baked into a constant.
        # The Transformer's ``_causal_mask`` reads ``inputs.shape[1]`` as a Python int under the
        # TorchScript exporter, freezing the seq axis; this is a defect in the (pinned) model
        # code, not in the export call, so surface it as an actionable contract failure.
        raise ValueError(
            f"ONNX graph rejected the verification input (batch={VERIFY_BATCH}, "
            f"seq={VERIFY_SEQ}); a dynamic axis was baked to a constant. The temporal seq axis "
            f"cannot be made dynamic while the model bakes inputs.shape[1] into its forward "
            f"(e.g. the Transformer causal mask). Original ORT error: {exc}"
        ) from exc

    expected_shape = _expected_output_shape(temporal, VERIFY_BATCH, VERIFY_SEQ, coord_dim)
    expected_rank = TEMPORAL_OUTPUT_RANK if temporal else CNN_OUTPUT_RANK
    if ort_output.ndim != expected_rank or tuple(ort_output.shape) != expected_shape:
        raise ValueError(
            f"ONNX output shape {tuple(ort_output.shape)} != expected {expected_shape}"
        )

    max_abs_diff = float(np.max(np.abs(torch_output - ort_output)))
    logger.info("ONNX parity: max abs diff %.3e (atol %.3e)", max_abs_diff, atol)
    if max_abs_diff >= atol:
        raise ValueError(
            f"ONNX parity failed: max abs diff {max_abs_diff:.3e} >= atol {atol:.3e}"
        )
    return max_abs_diff


def export_gesture_to_onnx(model: nn.Module, config: ModelConfig, output_path: str) -> None:
    """Export the gesture classifier to an ONNX graph matching the gesture contract.

    The gesture model is a single-crop classifier (``[B, C, H, W] -> [B, num_gesture_classes]``),
    so its graph has the gesture I/O names, a dynamic batch axis on both input and output, and a
    rank-2 logits output. ``dynamo=False`` selects the legacy TorchScript exporter (it honors
    ``dynamic_axes``; the torch 2.9 dynamo exporter ignores it).

    Args:
        model: a built gesture classifier producing ``[B, num_gesture_classes]`` logits.
        config: the model's frozen config (provides input channels and crop size).
        output_path: filesystem path for the exported ``.onnx`` file.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy = torch.randn(
        EXPORT_DUMMY_BATCH, config.in_channels, config.crop_size, config.crop_size
    )
    dynamic_axes: dict[str, dict[int, str]] = {
        ONNX_INPUT_NAME_GESTURE: {0: ONNX_DYNAMIC_AXIS_BATCH},
        ONNX_OUTPUT_NAME_GESTURE: {0: ONNX_DYNAMIC_AXIS_BATCH},
    }

    logger.info(
        "exporting gesture model %s -> %s (opset %d)",
        type(model).__name__,
        destination,
        ONNX_OPSET,
    )
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(destination),
            opset_version=ONNX_OPSET,
            input_names=[ONNX_INPUT_NAME_GESTURE],
            output_names=[ONNX_OUTPUT_NAME_GESTURE],
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            dynamo=False,
        )
    logger.info("wrote gesture ONNX graph: %s", destination)


def verify_gesture_onnx_parity(model: nn.Module, onnx_path: str, atol: float) -> float:
    """Assert the exported gesture ONNX graph matches the torch model on a multi-sample batch.

    Runs the torch model and an :class:`onnxruntime.InferenceSession` on the SAME random input at a
    batch that differs from the export dummy (``VERIFY_BATCH`` != ``EXPORT_DUMMY_BATCH``), which a
    baked (static) batch axis would reject — so a passing run proves the batch axis is dynamic. Also
    checks the output is rank-2 ``[batch, num_gesture_classes]`` and that torch/ORT agree to
    ``atol``. Deliberately does NOT use the keypoint shape helpers (the gesture model has no
    :class:`KeypointHead`).

    Args:
        model: the SAME torch gesture model that was exported (kept in ``eval`` mode here).
        onnx_path: path to the exported ``.onnx`` file.
        atol: maximum allowed absolute difference between torch and ORT outputs.

    Returns:
        The observed maximum absolute difference (for logging/inspection).

    Raises:
        ValueError: if the output shape/rank is wrong or parity exceeds ``atol``.
    """
    crop_size = _gesture_crop_size(model)
    dummy = torch.randn(VERIFY_BATCH, IN_CHANNELS_RGB, crop_size, crop_size)

    model.eval()
    with torch.inference_mode():
        torch_output = model(dummy).cpu().numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {ONNX_INPUT_NAME_GESTURE: dummy.cpu().numpy().astype(np.float32)}
    ort_output = cast(np.ndarray, session.run([ONNX_OUTPUT_NAME_GESTURE], ort_inputs)[0])

    expected_shape = (VERIFY_BATCH, NUM_GESTURE_CLASSES)
    if ort_output.ndim != GESTURE_OUTPUT_RANK or tuple(ort_output.shape) != expected_shape:
        raise ValueError(
            f"gesture ONNX output shape {tuple(ort_output.shape)} != expected {expected_shape}"
        )

    max_abs_diff = float(np.max(np.abs(torch_output - ort_output)))
    logger.info("gesture ONNX parity: max abs diff %.3e (atol %.3e)", max_abs_diff, atol)
    if max_abs_diff >= atol:
        raise ValueError(
            f"gesture ONNX parity failed: max abs diff {max_abs_diff:.3e} >= atol {atol:.3e}"
        )
    return max_abs_diff


def export_dynamic_to_onnx(model: nn.Module, config: ModelConfig, output_path: str) -> None:
    """Export the temporal dynamic-gesture model to an ONNX graph matching the dynamic contract.

    The dynamic model is a keypoint-sequence classifier (``[B, T, 42] -> [B,
    num_dynamic_gesture_classes]``), so its graph uses the dynamic I/O names, a dynamic batch axis
    on both input and output plus a dynamic seq axis on the input, and a rank-2 logits output.
    ``dynamo=False`` selects the legacy TorchScript exporter (it honors ``dynamic_axes``). The MHA
    fast-path is disabled during export because ``dynamic_transformer`` uses an
    :class:`~torch.nn.TransformerEncoder` whose fused kernel the TorchScript exporter cannot lower.

    Args:
        model: a built dynamic-gesture model producing ``[B, num_dynamic_gesture_classes]`` logits.
        config: the model's frozen config (provides the export-dummy clip length ``seq_len``).
        output_path: filesystem path for the exported ``.onnx`` file.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy = torch.randn(EXPORT_DUMMY_BATCH, config.seq_len, KEYPOINT_FEATURE_DIM)  # [1, T, 42]
    dynamic_axes: dict[str, dict[int, str]] = {
        ONNX_INPUT_NAME_DYNAMIC: {0: ONNX_DYNAMIC_AXIS_BATCH, 1: ONNX_DYNAMIC_AXIS_SEQ},
        ONNX_OUTPUT_NAME_DYNAMIC: {0: ONNX_DYNAMIC_AXIS_BATCH},
    }

    logger.info(
        "exporting dynamic-gesture model %s -> %s (opset %d)",
        type(model).__name__,
        destination,
        ONNX_OPSET,
    )
    # Disable the fused multi-head-attention fast path during export only (see export_to_onnx): the
    # fused kernel traces to an op the TorchScript ONNX exporter cannot lower.
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model,
                dummy,
                str(destination),
                opset_version=ONNX_OPSET,
                input_names=[ONNX_INPUT_NAME_DYNAMIC],
                output_names=[ONNX_OUTPUT_NAME_DYNAMIC],
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
    logger.info("wrote dynamic-gesture ONNX graph: %s", destination)


def verify_dynamic_onnx_parity(model: nn.Module, onnx_path: str, atol: float) -> float:
    """Assert the dynamic-gesture ONNX graph matches the torch model on a multi-sample batch.

    Runs the torch model and an :class:`onnxruntime.InferenceSession` on the SAME random keypoint
    clip at a batch that differs from the export dummy (``VERIFY_BATCH`` != ``EXPORT_DUMMY_BATCH``),
    which a baked (static) batch axis would reject — so a passing run proves the batch axis is
    dynamic. The clip length matches the export dummy's ``config.seq_len`` (the
    ``dynamic_transformer`` causal mask bakes the seq length under the TorchScript exporter, so only
    batch is varied here — the same posture as the keypoint transformer's parity test). Checks the
    output is rank-2 ``[batch, num_dynamic_gesture_classes]`` and that torch/ORT agree to ``atol``.

    Args:
        model: the SAME torch dynamic-gesture model that was exported (kept in ``eval`` mode here).
        onnx_path: path to the exported ``.onnx`` file.
        atol: maximum allowed absolute difference between torch and ORT outputs.

    Returns:
        The observed maximum absolute difference (for logging/inspection).

    Raises:
        ValueError: if the output shape/rank is wrong or parity exceeds ``atol``.
    """
    seq_len = _dynamic_seq_len(model)
    dummy = torch.randn(VERIFY_BATCH, seq_len, KEYPOINT_FEATURE_DIM)  # [VERIFY_BATCH, T, 42]

    model.eval()
    with torch.inference_mode():
        torch_output = model(dummy).cpu().numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {ONNX_INPUT_NAME_DYNAMIC: dummy.cpu().numpy().astype(np.float32)}
    ort_output = cast(np.ndarray, session.run([ONNX_OUTPUT_NAME_DYNAMIC], ort_inputs)[0])

    expected_shape = (VERIFY_BATCH, NUM_DYNAMIC_GESTURE_CLASSES)
    if ort_output.ndim != DYNAMIC_OUTPUT_RANK or tuple(ort_output.shape) != expected_shape:
        raise ValueError(
            f"dynamic ONNX output shape {tuple(ort_output.shape)} != expected {expected_shape}"
        )

    max_abs_diff = float(np.max(np.abs(torch_output - ort_output)))
    logger.info("dynamic ONNX parity: max abs diff %.3e (atol %.3e)", max_abs_diff, atol)
    if max_abs_diff >= atol:
        raise ValueError(
            f"dynamic ONNX parity failed: max abs diff {max_abs_diff:.3e} >= atol {atol:.3e}"
        )
    return max_abs_diff


def export_two_hand_to_onnx(model: nn.Module, config: ModelConfig, output_path: str) -> None:
    """Export a two-hand interaction classifier to ONNX matching the two-hand contract.

    The two-hand model is a fused keypoint-sequence classifier
    (``[B, T, 84] -> [B, NUM_TWO_HAND_INTERACTION_CLASSES]``), so its graph uses the two-hand I/O
    names, a dynamic batch axis on both input and output plus a dynamic seq axis on the input, and a
    rank-2 logits output. ``dynamo=False`` selects the legacy TorchScript exporter (it honors
    ``dynamic_axes``). The MHA fast-path is disabled during export because
    ``dynamic_transformer_two_hand`` uses an :class:`~torch.nn.TransformerEncoder` whose fused
    kernel the TorchScript exporter cannot lower.

    Args:
        model: a built two-hand model producing ``[B, NUM_TWO_HAND_INTERACTION_CLASSES]`` logits.
        config: the model's frozen config (provides the export-dummy clip length ``seq_len``).
        output_path: filesystem path for the exported ``.onnx`` file.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy = torch.randn(EXPORT_DUMMY_BATCH, config.seq_len, TWO_HAND_FEATURE_DIM)  # [1, T, 84]
    dynamic_axes: dict[str, dict[int, str]] = {
        ONNX_INPUT_NAME_TWO_HAND: {0: ONNX_DYNAMIC_AXIS_BATCH, 1: ONNX_DYNAMIC_AXIS_SEQ},
        ONNX_OUTPUT_NAME_TWO_HAND: {0: ONNX_DYNAMIC_AXIS_BATCH},
    }

    logger.info(
        "exporting two-hand model %s -> %s (opset %d)",
        type(model).__name__,
        destination,
        ONNX_OPSET,
    )
    # Disable the fused multi-head-attention fast path during export only (see export_to_onnx): the
    # fused kernel traces to an op the TorchScript ONNX exporter cannot lower.
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model,
                dummy,
                str(destination),
                opset_version=ONNX_OPSET,
                input_names=[ONNX_INPUT_NAME_TWO_HAND],
                output_names=[ONNX_OUTPUT_NAME_TWO_HAND],
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
    logger.info("wrote two-hand ONNX graph: %s", destination)


def verify_two_hand_onnx_parity(model: nn.Module, onnx_path: str, atol: float) -> float:
    """Assert the two-hand ONNX graph matches the torch model on a multi-sample batch.

    Runs the torch model and an :class:`onnxruntime.InferenceSession` on the SAME random keypoint
    clip at a batch that differs from the export dummy (``VERIFY_BATCH`` != ``EXPORT_DUMMY_BATCH``),
    which a baked (static) batch axis would reject — so a passing run proves the batch axis is
    dynamic. The clip length matches the export dummy's ``config.seq_len`` (the
    ``dynamic_transformer_two_hand`` causal mask bakes the seq length under the TorchScript
    exporter, so only batch is varied here — same posture as :func:`verify_dynamic_onnx_parity`).
    Checks
    the output is rank-2 ``[batch, NUM_TWO_HAND_INTERACTION_CLASSES]`` and that torch/ORT agree to
    ``atol``.

    Args:
        model: the SAME torch two-hand model that was exported (kept in ``eval`` mode here).
        onnx_path: path to the exported ``.onnx`` file.
        atol: maximum allowed absolute difference between torch and ORT outputs.

    Returns:
        The observed maximum absolute difference (for logging/inspection).

    Raises:
        ValueError: if the output shape/rank is wrong or parity exceeds ``atol``.
    """
    seq_len = _dynamic_seq_len(model)
    dummy = torch.randn(VERIFY_BATCH, seq_len, TWO_HAND_FEATURE_DIM)  # [VERIFY_BATCH, T, 84]

    model.eval()
    with torch.inference_mode():
        torch_output = model(dummy).cpu().numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {ONNX_INPUT_NAME_TWO_HAND: dummy.cpu().numpy().astype(np.float32)}
    ort_output = cast(np.ndarray, session.run([ONNX_OUTPUT_NAME_TWO_HAND], ort_inputs)[0])

    expected_shape = (VERIFY_BATCH, NUM_TWO_HAND_INTERACTION_CLASSES)
    if ort_output.ndim != TWO_HAND_OUTPUT_RANK or tuple(ort_output.shape) != expected_shape:
        raise ValueError(
            f"two-hand ONNX output shape {tuple(ort_output.shape)} != expected {expected_shape}"
        )

    max_abs_diff = float(np.max(np.abs(torch_output - ort_output)))
    logger.info("two-hand ONNX parity: max abs diff %.3e (atol %.3e)", max_abs_diff, atol)
    if max_abs_diff >= atol:
        raise ValueError(
            f"two-hand ONNX parity failed: max abs diff {max_abs_diff:.3e} >= atol {atol:.3e}"
        )
    return max_abs_diff


def _dynamic_seq_len(model: nn.Module) -> int:
    """Recover the export/verify clip length for a dynamic-gesture model from its config-fed buffer.

    The seq length only sizes the verification dummy (the exported batch axis stays dynamic); the
    model itself carries no static T, so fall back to :data:`DEFAULT_DYNAMIC_SEQ_LEN`.
    """
    seq_len = getattr(model, "seq_len", None)
    if isinstance(seq_len, int):
        return seq_len
    return DEFAULT_DYNAMIC_SEQ_LEN


def _gesture_crop_size(model: nn.Module) -> int:
    """Recover the square crop side the gesture model expects (from its encoder config or default).

    The gesture classifier wraps the shared :class:`HandCropEncoder`; the contract crop side is the
    :class:`ModelConfig` default, so fall back to it when the encoder does not surface one.
    """
    encoder = getattr(model, "encoder", None)
    crop_size = getattr(encoder, "crop_size", None)
    if isinstance(crop_size, int):
        return crop_size
    return ModelConfig().crop_size


def _config_of(model: BaseEstimator) -> ModelConfig:
    """Recover the :class:`ModelConfig` used to build ``model`` from its keypoint head."""
    head = _keypoint_head(model)
    return ModelConfig(
        num_keypoints=head._num_keypoints,
        coord_dim=head._coord_dim,
    )


def _keypoint_head(model: BaseEstimator) -> KeypointHead:
    """Return the model's :class:`KeypointHead` (named ``head`` on CNN, ``_head`` on temporal)."""
    for attribute in ("head", "_head"):
        head = getattr(model, attribute, None)
        if isinstance(head, KeypointHead):
            return head
    raise ValueError(f"model {type(model).__name__} exposes no keypoint head")


def _infer_coord_dim(model: BaseEstimator) -> int:
    """Coordinate dimension D read from the model's keypoint head."""
    return _keypoint_head(model)._coord_dim


def load_checkpoint(model_name: str, checkpoint_path: str) -> tuple[BaseEstimator, ModelConfig]:
    """Load a trained checkpoint (state_dict + saved :class:`ModelConfig`) and rebuild the model.

    The checkpoint is a trusted local file written by ``train.py`` as a dict with
    ``state_dict`` / ``config`` / ``model_name`` keys (see ``train.py``'s ``CKPT_KEY_*``
    constants). ``train.py`` serializes the config with ``dataclasses.asdict`` (a plain dict), so
    this reconstructs :class:`ModelConfig` from a dict; a saved :class:`ModelConfig` instance is
    also accepted. ``weights_only=False`` is required to unpickle a config dataclass instance if one
    is present (torch 2.6+ defaults to ``True``, which refuses arbitrary classes).

    Args:
        model_name: registered model name to rebuild.
        checkpoint_path: path to the ``.pt`` checkpoint.

    Returns:
        ``(model, config)`` with the model in ``eval`` mode and weights loaded.

    Raises:
        FileNotFoundError: if ``checkpoint_path`` does not exist.
        KeyError: if the checkpoint lacks the expected keys.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint missing: {path}")

    # Trusted local checkpoint produced by our own train.py; weights_only=False is needed to
    # restore the pickled ModelConfig dataclass alongside the tensors.
    payload = torch.load(path, map_location="cpu", weights_only=False)

    if CHECKPOINT_KEY_CONFIG not in payload or CHECKPOINT_KEY_STATE not in payload:
        raise KeyError(
            f"checkpoint {path} must contain '{CHECKPOINT_KEY_CONFIG}' and "
            f"'{CHECKPOINT_KEY_STATE}'; found keys {sorted(payload)}"
        )

    saved_config = payload[CHECKPOINT_KEY_CONFIG]
    if isinstance(saved_config, ModelConfig):
        config = saved_config
    elif isinstance(saved_config, dict):
        # train.py persists the config via dataclasses.asdict(...) -> rebuild the dataclass.
        config = ModelConfig(**saved_config)
    else:
        raise KeyError(
            f"checkpoint '{CHECKPOINT_KEY_CONFIG}' must be a ModelConfig or a dict; "
            f"got {type(saved_config)}"
        )

    saved_name = payload.get(CHECKPOINT_KEY_MODEL, model_name)
    if saved_name != model_name:
        logger.warning(
            "checkpoint model_name '%s' differs from requested '%s'; using requested",
            saved_name,
            model_name,
        )

    model = build_model(model_name, config)
    model.load_state_dict(payload[CHECKPOINT_KEY_STATE])
    model.eval()
    logger.info("loaded checkpoint %s (coord_dim=%d)", path, config.coord_dim)
    return model, config


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the export entry point."""
    parser = argparse.ArgumentParser(description="Export a trained hand-pose checkpoint to ONNX.")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True, help="model architecture")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="path to the trained checkpoint, e.g. checkpoints/<model>/model.pt",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="destination .onnx path, e.g. checkpoints/<model>/model.onnx",
    )
    parser.add_argument(
        "--coord-dim",
        type=int,
        default=None,
        help="override keypoint coord dim D (default: taken from the checkpoint config)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="clip length T for the temporal export dummy (the exported seq axis stays dynamic)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_PARITY_ATOL,
        help="max allowed torch-vs-ONNX abs diff for the parity check",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Export a checkpoint to ONNX then verify torch/ORT parity. Returns a process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)

    if args.model == GESTURE_MODEL_NAME:
        # load_checkpoint rebuilds ModelConfig (incl. num_gesture_classes) from the saved dict and
        # registers the gesture model. Import the gesture module lazily here — NOT at module level —
        # so the keypoint export/test path stays importable even before gesture.py exists.
        import src.models.gesture

        model, config = load_checkpoint(args.model, args.checkpoint)
        export_gesture_to_onnx(model, config, args.output)
        max_abs_diff = verify_gesture_onnx_parity(model, args.output, args.atol)
        logger.info("gesture export + parity OK (max abs diff %.3e)", max_abs_diff)
        return 0

    if args.model in DYNAMIC_MODEL_NAMES:
        # Lazy import so the keypoint export/test path stays importable even before
        # dynamic_gesture.py exists; load_checkpoint rebuilds ModelConfig (incl. seq_len + the
        # dynamic class count) from the saved dict and registers the dynamic-gesture models.
        import src.models.dynamic_gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)

        model, config = load_checkpoint(args.model, args.checkpoint)
        # --seq-len only resizes the export/verify clip; rebuild config so both pick up the same T
        # (the transformer bakes the seq length, so export and verify MUST use one value).
        if args.seq_len is not None:
            config = ModelConfig(**{**config.__dict__, "seq_len": args.seq_len})
        # Stash the clip length on the model so the fixed-signature verifier recovers it.
        model.seq_len = config.seq_len  # type: ignore[assignment]
        export_dynamic_to_onnx(model, config, args.output)
        max_abs_diff = verify_dynamic_onnx_parity(model, args.output, args.atol)
        logger.info("dynamic-gesture export + parity OK (max abs diff %.3e)", max_abs_diff)
        return 0

    if args.model in TWO_HAND_MODEL_NAMES:
        # Lazy import so the keypoint export/test path stays importable even before
        # dynamic_gesture.py exists; load_checkpoint rebuilds ModelConfig (incl. seq_len + the
        # two-hand interaction class count) from the saved dict and registers the two-hand models.
        import src.models.dynamic_gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)

        model, config = load_checkpoint(args.model, args.checkpoint)
        # --seq-len only resizes the export/verify clip; rebuild config so both pick up the same T
        # (the transformer bakes the seq length, so export and verify MUST use one value).
        if args.seq_len is not None:
            config = ModelConfig(**{**config.__dict__, "seq_len": args.seq_len})
        # Stash the clip length on the model so the fixed-signature verifier recovers it.
        model.seq_len = config.seq_len  # type: ignore[assignment]
        export_two_hand_to_onnx(model, config, args.output)
        max_abs_diff = verify_two_hand_onnx_parity(model, args.output, args.atol)
        logger.info("two-hand export + parity OK (max abs diff %.3e)", max_abs_diff)
        return 0

    model, config = load_checkpoint(args.model, args.checkpoint)

    # The saved config is authoritative for coord_dim; a disagreeing --coord-dim is a contradiction.
    if args.coord_dim is not None and args.coord_dim != config.coord_dim:
        raise ValueError(
            f"--coord-dim {args.coord_dim} disagrees with checkpoint coord_dim {config.coord_dim}; "
            "coord_dim is fixed by the trained weights"
        )
    # --seq-len only resizes the temporal export dummy; rebuild config so export picks it up.
    if args.seq_len is not None and model.temporal:
        config = ModelConfig(**{**config.__dict__, "seq_len": args.seq_len})

    export_to_onnx(model, config, args.output)
    max_abs_diff = verify_onnx_parity(model, args.output, args.atol)
    logger.info("export + parity OK (max abs diff %.3e)", max_abs_diff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
