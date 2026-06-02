"""Tests for the temporal dynamic (motion) gesture recognizer.

All hermetic: tiny synthetic tensors / procedurally generated clips, CPU only, no real data. Covers
the model forward + backward shapes, the synthetic dataset schema for all 8 classes, and the
dynamic-gesture ONNX export + parity (rank-2 logits, dynamic batch axis).
"""

from __future__ import annotations

from pathlib import Path

import torch

import src.models.dynamic_gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)
from src.contracts import (
    DYNAMIC_GESTURE_CLASSES,
    NUM_DYNAMIC_GESTURE_CLASSES,
)
from src.data.dynamic_gesture_dataset import (
    KEYPOINT_FEATURE_DIM,
    SAMPLE_KEY_KEYPOINT_CLIP,
    SAMPLE_KEY_LABEL,
    SyntheticDynamicGestureDataset,
)
from src.export_onnx import (
    DEFAULT_PARITY_ATOL,
    DYNAMIC_MODEL_NAMES,
    VERIFY_BATCH,
    export_dynamic_to_onnx,
    verify_dynamic_onnx_parity,
)
from src.models.base import ModelConfig, build_model

_BATCH: int = 2
_SEQ_LEN: int = 8


def _tiny_config(seq_len: int = _SEQ_LEN) -> ModelConfig:
    """A small dynamic-gesture config (narrow widths/depth); nhead divides d_model."""
    return ModelConfig(
        seq_len=seq_len,
        hidden_size=16,
        num_layers=1,
        d_model=16,
        nhead=2,
        depth=1,
        ffn_dim=32,
    )


def test_registry_contains_dynamic_models() -> None:
    """Both dynamic-gesture models are registered under their contract names."""
    from src.models.base import MODEL_REGISTRY

    assert set(DYNAMIC_MODEL_NAMES) <= set(MODEL_REGISTRY)


def test_dynamic_models_forward_shape() -> None:
    """Each model maps ``[B, T, 42] -> [B, num_dynamic_gesture_classes]`` (one class per clip)."""
    config = _tiny_config()
    clip = torch.rand(_BATCH, _SEQ_LEN, KEYPOINT_FEATURE_DIM)
    for model_name in DYNAMIC_MODEL_NAMES:
        model = build_model(model_name, config)
        logits = model(clip)
        assert logits.shape == (_BATCH, NUM_DYNAMIC_GESTURE_CLASSES)


def test_dynamic_models_gradients_flow() -> None:
    """A backward pass populates gradients on every parameter of each model."""
    config = _tiny_config()
    clip = torch.rand(_BATCH, _SEQ_LEN, KEYPOINT_FEATURE_DIM)
    labels = torch.randint(0, NUM_DYNAMIC_GESTURE_CLASSES, (_BATCH,))
    criterion = torch.nn.CrossEntropyLoss()
    for model_name in DYNAMIC_MODEL_NAMES:
        model = build_model(model_name, config)
        model.train()
        loss = criterion(model(clip), labels)
        loss.backward()
        assert all(param.grad is not None for param in model.parameters() if param.requires_grad)


def test_synthetic_dataset_schema_and_shapes() -> None:
    """Samples carry the right keys, a ``[seq_len, 42]`` float clip, and a valid integer label."""
    dataset = SyntheticDynamicGestureDataset(
        num_samples=NUM_DYNAMIC_GESTURE_CLASSES, seq_len=_SEQ_LEN
    )
    sample = dataset[0]
    assert set(sample) == {SAMPLE_KEY_KEYPOINT_CLIP, SAMPLE_KEY_LABEL}
    clip = sample[SAMPLE_KEY_KEYPOINT_CLIP]
    assert isinstance(clip, torch.Tensor)
    assert clip.shape == (_SEQ_LEN, KEYPOINT_FEATURE_DIM)
    assert clip.dtype == torch.float32
    assert (clip >= 0.0).all() and (clip <= 1.0).all()  # crop-relative coords stay in [0, 1]
    assert isinstance(sample[SAMPLE_KEY_LABEL], int)
    assert 0 <= sample[SAMPLE_KEY_LABEL] < NUM_DYNAMIC_GESTURE_CLASSES


def test_synthetic_dataset_covers_all_classes() -> None:
    """A round-robin dataset produces every one of the 8 dynamic classes at least once."""
    dataset = SyntheticDynamicGestureDataset(
        num_samples=NUM_DYNAMIC_GESTURE_CLASSES, seq_len=_SEQ_LEN
    )
    seen = {dataset[index][SAMPLE_KEY_LABEL] for index in range(len(dataset))}
    assert seen == set(range(len(DYNAMIC_GESTURE_CLASSES)))


def test_dynamic_export_and_parity(tmp_path: Path) -> None:
    """export_dynamic_to_onnx -> verify_dynamic_onnx_parity passes at a dynamic batch."""
    config = _tiny_config()
    for model_name in DYNAMIC_MODEL_NAMES:
        model = build_model(model_name, config)
        model.seq_len = config.seq_len  # type: ignore[assignment]  (fed to the fixed-sig verifier)
        output_path = str(tmp_path / f"{model_name}.onnx")
        export_dynamic_to_onnx(model, config, output_path)
        max_abs_diff = verify_dynamic_onnx_parity(model, output_path, atol=DEFAULT_PARITY_ATOL)
        assert max_abs_diff < DEFAULT_PARITY_ATOL


def test_dynamic_onnx_output_shape(tmp_path: Path) -> None:
    """The exported ONNX logits are ``[VERIFY_BATCH, num_dynamic_gesture_classes]`` at run time."""
    import numpy as np
    import onnxruntime as ort

    from src.contracts import ONNX_INPUT_NAME_DYNAMIC, ONNX_OUTPUT_NAME_DYNAMIC

    config = _tiny_config()
    model = build_model(DYNAMIC_MODEL_NAMES[0], config)
    output_path = str(tmp_path / "dynamic.onnx")
    export_dynamic_to_onnx(model, config, output_path)

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    clip = np.random.rand(VERIFY_BATCH, config.seq_len, KEYPOINT_FEATURE_DIM).astype(np.float32)
    logits = session.run([ONNX_OUTPUT_NAME_DYNAMIC], {ONNX_INPUT_NAME_DYNAMIC: clip})[0]
    assert tuple(logits.shape) == (VERIFY_BATCH, NUM_DYNAMIC_GESTURE_CLASSES)


# --------------------------------------------------------------------------------------------- #
# Chirality flip-equivariance (the "wrong direction" fix for the single-hand dynamic recognizer)  #
# --------------------------------------------------------------------------------------------- #
def test_flip_mirrors_x_and_leaves_y_untouched() -> None:
    """A horizontal flip maps ``x -> 1 - x`` on every keypoint and never touches ``y``."""
    import numpy as np

    from src.data.dynamic_gesture_dataset import flip_clip_horizontal

    clip = np.random.rand(_SEQ_LEN, KEYPOINT_FEATURE_DIM).astype(np.float32)
    flipped, _ = flip_clip_horizontal(clip, label=0)
    assert np.allclose(flipped[:, 0::2], 1.0 - clip[:, 0::2])  # x columns mirrored
    assert np.allclose(flipped[:, 1::2], clip[:, 1::2])  # y columns untouched


def test_flip_is_label_equivariant_with_literal_swipe_swap() -> None:
    """Lateral swipes swap under a flip; axis-symmetric classes keep their label (literal checks).

    Asserting the literal expected class names — NOT the shared swap map — so a bug in the map can't
    pass both the augmentation and this test.
    """
    import numpy as np

    from src.data.dynamic_gesture_dataset import flip_clip_horizontal

    clip = np.random.rand(_SEQ_LEN, KEYPOINT_FEATURE_DIM).astype(np.float32)
    index = DYNAMIC_GESTURE_CLASSES.index

    # Equivariance: physically reversing the left/right axis swaps the lateral swipe labels.
    assert flip_clip_horizontal(clip, index("swipe_left"))[1] == index("swipe_right")
    assert flip_clip_horizontal(clip, index("swipe_right"))[1] == index("swipe_left")
    # Invariance for the axis-symmetric classes (this is what fixes left-hand "wrong direction").
    for unchanged in ("zoom_in", "zoom_out", "click", "idle", "swipe_up", "swipe_down"):
        assert flip_clip_horizontal(clip, index(unchanged))[1] == index(unchanged)


def test_augmented_synthetic_dataset_stays_in_unit_square() -> None:
    """Scale + rotation + flip augmentation keeps every coordinate clamped to ``[0, 1]``."""
    from src.data.dynamic_gesture_dataset import SyntheticDynamicGestureDataset

    dataset = SyntheticDynamicGestureDataset(num_samples=64, seq_len=_SEQ_LEN, augment=True)
    for sample_index in range(len(dataset)):
        clip = dataset[sample_index][SAMPLE_KEY_KEYPOINT_CLIP]
        assert clip.shape == (_SEQ_LEN, KEYPOINT_FEATURE_DIM)
        assert (clip >= 0.0).all() and (clip <= 1.0).all()
        assert 0 <= dataset[sample_index][SAMPLE_KEY_LABEL] < NUM_DYNAMIC_GESTURE_CLASSES
