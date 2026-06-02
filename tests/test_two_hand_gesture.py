"""Tests for the two-hand interaction (motion) classifier.

All hermetic: tiny synthetic tensors / procedurally generated clips, CPU only, no real data. Covers
the two registered two-hand models (forward + backward shapes), the synthetic two-hand dataset
schema, the ONNX export + parity (rank-2 logits, dynamic batch + seq axes), a 1-epoch CPU smoke
train, the confusion/metrics math, and the learned two-hand path reaching the emitted message.

Several sibling modules (``src.data.two_hand_keypoint_dataset``, the two-hand functions in
``src.export_onnx``, ``src.train_two_hand_gesture``, ``src.benchmark.two_hand_interaction_eval``)
may not be finished at runtime. Their symbols are imported INSIDE the test bodies so a missing
sibling fails only that one test with a clean ``ImportError`` — the model / registry /
dataset-schema tests, whose dependencies all exist, still run and pass independently.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import src.models.dynamic_gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)
from src.contracts import (
    NUM_TWO_HAND_INTERACTION_CLASSES,
    TWO_HAND_FEATURE_DIM,
    TWO_HAND_INTERACTION_CLASSES,
)
from src.models.base import ModelConfig, build_model

# Frozen contract model names (literals, NOT imported from the export sibling, so the registry /
# forward / gradient tests below do not couple to a possibly-unfinished ``src.export_onnx``).
_TWO_HAND_MODEL_NAMES: tuple[str, ...] = (
    "dynamic_gru_two_hand",
    "dynamic_transformer_two_hand",
)

_BATCH: int = 2
_SEQ_LEN: int = 8


def _tiny_config(seq_len: int = _SEQ_LEN) -> ModelConfig:
    """A small two-hand config (narrow widths/depth); nhead divides d_model."""
    return ModelConfig(
        seq_len=seq_len,
        hidden_size=16,
        num_layers=1,
        d_model=16,
        nhead=2,
        depth=1,
        ffn_dim=32,
    )


def test_registry_contains_two_hand_models() -> None:
    """Both two-hand models are registered under their frozen contract names."""
    from src.models.base import MODEL_REGISTRY

    assert set(_TWO_HAND_MODEL_NAMES) <= set(MODEL_REGISTRY)


def test_two_hand_models_forward_shape() -> None:
    """Each model maps ``[2, 8, 84] -> [2, 6]`` (one two-hand class per clip)."""
    config = _tiny_config()
    clip = torch.rand(_BATCH, _SEQ_LEN, TWO_HAND_FEATURE_DIM)
    for model_name in _TWO_HAND_MODEL_NAMES:
        model = build_model(model_name, config)
        logits = model(clip)
        assert logits.shape == (_BATCH, NUM_TWO_HAND_INTERACTION_CLASSES)


def test_two_hand_models_gradients_flow() -> None:
    """A backward pass populates gradients on every parameter of each model."""
    config = _tiny_config()
    clip = torch.rand(_BATCH, _SEQ_LEN, TWO_HAND_FEATURE_DIM)
    labels = torch.randint(0, NUM_TWO_HAND_INTERACTION_CLASSES, (_BATCH,))
    criterion = torch.nn.CrossEntropyLoss()
    for model_name in _TWO_HAND_MODEL_NAMES:
        model = build_model(model_name, config)
        model.train()
        loss = criterion(model(clip), labels)
        loss.backward()
        assert all(param.grad is not None for param in model.parameters() if param.requires_grad)


def test_synthetic_two_hand_dataset_schema() -> None:
    """Samples carry the right keys, a ``[8, 84]`` float32 clip, a label in ``[0, 6)``; len matches.

    Two-hand coords are frame-diagonal-normalized (NOT crop-relative), so — unlike the single-hand
    dynamic dataset — there is deliberately NO ``[0, 1]`` range assertion here.
    """
    from src.data.dynamic_gesture_dataset import SAMPLE_KEY_KEYPOINT_CLIP, SAMPLE_KEY_LABEL
    from src.data.two_hand_keypoint_dataset import SyntheticTwoHandGestureDataset

    dataset = SyntheticTwoHandGestureDataset(
        num_samples=NUM_TWO_HAND_INTERACTION_CLASSES, seq_len=_SEQ_LEN
    )
    sample = dataset[0]
    assert set(sample) == {SAMPLE_KEY_KEYPOINT_CLIP, SAMPLE_KEY_LABEL}
    clip = sample[SAMPLE_KEY_KEYPOINT_CLIP]
    assert isinstance(clip, torch.Tensor)
    assert clip.shape == (_SEQ_LEN, TWO_HAND_FEATURE_DIM)
    assert clip.dtype == torch.float32
    label = sample[SAMPLE_KEY_LABEL]
    assert isinstance(label, int)
    assert 0 <= label < NUM_TWO_HAND_INTERACTION_CLASSES

    labels = dataset.labels()
    assert len(labels) == len(dataset)
    assert all(0 <= value < NUM_TWO_HAND_INTERACTION_CLASSES for value in labels)


def test_two_hand_export_and_parity(tmp_path: Path) -> None:
    """export_two_hand_to_onnx -> verify_two_hand_onnx_parity passes for both models.

    Parity is checked at the exported seq (varying the BATCH axis, the established posture of
    ``verify_dynamic_onnx_parity``). The GRU is additionally run at a DIFFERENT seq length to prove
    its seq axis is genuinely dynamic; the transformer bakes the seq length into its attention
    Reshape constants under the TorchScript exporter (identical to the existing
    ``dynamic_transformer``), so only the batch axis is dynamic for it — exercising a different seq
    there would (correctly) raise, so it is deliberately not asserted.
    """
    import onnxruntime as ort

    from src.contracts import ONNX_INPUT_NAME_TWO_HAND, ONNX_OUTPUT_NAME_TWO_HAND
    from src.export_onnx import (
        DEFAULT_PARITY_ATOL,
        VERIFY_BATCH,
        export_two_hand_to_onnx,
        verify_two_hand_onnx_parity,
    )

    config = _tiny_config()
    for model_name in _TWO_HAND_MODEL_NAMES:
        model = build_model(model_name, config)
        model.seq_len = config.seq_len  # type: ignore[assignment]  (fed to the fixed-sig verifier)
        output_path = str(tmp_path / f"{model_name}.onnx")
        export_two_hand_to_onnx(model, config, output_path)

        max_abs_diff = verify_two_hand_onnx_parity(model, output_path, atol=DEFAULT_PARITY_ATOL)
        assert max_abs_diff < DEFAULT_PARITY_ATOL

        session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        # Batch axis is dynamic for both models: run at the exported seq, asserting logits shape.
        clip = np.random.rand(VERIFY_BATCH, config.seq_len, TWO_HAND_FEATURE_DIM).astype(np.float32)
        logits = session.run([ONNX_OUTPUT_NAME_TWO_HAND], {ONNX_INPUT_NAME_TWO_HAND: clip})[0]
        assert tuple(logits.shape) == (VERIFY_BATCH, NUM_TWO_HAND_INTERACTION_CLASSES)

        # The GRU's seq axis is genuinely dynamic; prove it with a DIFFERENT run-time seq length.
        if "gru" in model_name:
            other_seq = config.seq_len + 2
            clip2 = np.random.rand(VERIFY_BATCH, other_seq, TWO_HAND_FEATURE_DIM).astype(np.float32)
            logits2 = session.run([ONNX_OUTPUT_NAME_TWO_HAND], {ONNX_INPUT_NAME_TWO_HAND: clip2})[0]
            assert tuple(logits2.shape) == (VERIFY_BATCH, NUM_TWO_HAND_INTERACTION_CLASSES)


def test_two_hand_smoke_train_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 1-epoch CPU train through main() (synthetic-only) completes and writes a checkpoint."""
    import src.train_two_hand_gesture as tthg

    monkeypatch.setattr(
        tthg, "CONFUSION_REPORT_TEMPLATE", str(tmp_path / "{model}_confusion.json")
    )
    output = tmp_path / "model.pt"
    return_code = tthg.main(
        [
            "--model", "dynamic_gru_two_hand",
            "--epochs", "1",
            "--device", "cpu",
            "--num-synthetic", "48",
            "--batch-size", "8",
            "--num-workers", "0",
            "--seq-len", "8",
            "--output", str(output),
        ]
    )
    assert return_code == 0
    assert output.is_file()
    payload = torch.load(output, map_location="cpu", weights_only=False)
    assert payload["model_name"] == "dynamic_gru_two_hand"


def test_confusion_and_metrics_math() -> None:
    """A known ``y_true`` / ``y_pred`` yields the hand-computed accuracy and macro-F1.

    All six classes appear in ``y_true`` (so the macro-F1 denominator is pinned at 6 regardless of
    the zero-support averaging convention) and exactly one sample is misclassified (so accuracy is
    strictly below 1.0 and the math is actually exercised).
    """
    from src.benchmark.two_hand_interaction_eval import confusion_and_metrics

    # One sample per class, in order 0..5; class 5 is misclassified as class 0.
    y_true = [0, 1, 2, 3, 4, 5]
    y_pred = [0, 1, 2, 3, 4, 0]

    metrics = confusion_and_metrics(y_true, y_pred, NUM_TWO_HAND_INTERACTION_CLASSES)

    # 5 of 6 correct.
    assert metrics["accuracy"] == pytest.approx(5.0 / 6.0)

    # Per-class F1: classes 1-4 are perfect (F1 = 1.0). Class 0 has TP=1, FP=1 (the stray 5->0),
    # FN=0 -> precision 1/2, recall 1 -> F1 = 2*(0.5*1)/(0.5+1) = 2/3. Class 5 has TP=0 -> F1 = 0.
    expected_macro_f1 = (4 * 1.0 + (2.0 / 3.0) + 0.0) / NUM_TWO_HAND_INTERACTION_CLASSES
    assert metrics["macro_f1"] == pytest.approx(expected_macro_f1)


# --------------------------------------------------------------------------------------------- #
# Learned two-hand path reaching the emitted message                                            #
#                                                                                                #
# Mirrors ``test_process_crop_emits_two_hand_zoom`` but at the LEARNED level: a fake two-hand    #
# session is injected via the pinned attribute ``_two_hand_session`` and its logits argmax to    #
# ``two_hand_zoom_in``; matched-timestamp Left+Right crops are driven through the public          #
# ``_process_crop_message`` and the emitted message's ``two_hand_interaction`` is asserted.       #
# --------------------------------------------------------------------------------------------- #
from src.contracts import (  # noqa: E402  (kept beside the infer-server test it supports)
    CROP_SIZE,
    NUM_KEYPOINTS,
)
from src.inference.infer_server import PoseWorker  # noqa: E402

_COORD_DIM_2D: int = 2
_CHANNELS: int = 3
_FRAME_WIDTH: int = 640
_FRAME_HEIGHT: int = 480
_CROP_TOP: int = 50
_DECODE_CONFIDENCE: float = 0.9
_DECODE_TIMESTAMP: float = 123.0
_ZOOM_IN_INDEX: int = TWO_HAND_INTERACTION_CLASSES.index("two_hand_zoom_in")


class _FakeTwoHandSession:
    """Fake learned two-hand session: ignores the clip and returns fixed ``[1, 6]`` logits.

    ``run`` is permissive on ``output_names`` (the exact output name the worker requests is not
    verifiable from the test) and simply argmaxes to the requested class.
    """

    def __init__(self, argmax_index: int) -> None:
        logits = np.full(NUM_TWO_HAND_INTERACTION_CLASSES, -10.0, dtype=np.float32)
        logits[argmax_index] = 10.0
        self._logits = logits
        self.last_feed: dict[str, np.ndarray] | None = None

    def run(self, _output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_feed = feed
        return [self._logits[np.newaxis, ...]]


class _PinchingSession:
    """Fake pose session whose thumb/index tips stay pinched (crop distance below threshold)."""

    def __init__(self, num_keypoints: int) -> None:
        from src.contracts import ONNX_OUTPUT_NAME
        from src.interaction.pinch_detector import INDEX_TIP_INDEX, THUMB_TIP_INDEX

        self._num_keypoints = num_keypoints
        self._thumb = THUMB_TIP_INDEX
        self._index = INDEX_TIP_INDEX
        self._output_name = ONNX_OUTPUT_NAME

    def run(self, output_names: list[str], _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert output_names == [self._output_name]
        out = np.full((1, self._num_keypoints, _COORD_DIM_2D), 0.5, dtype=np.float32)
        out[0, self._thumb] = (0.50, 0.50)
        out[0, self._index] = (0.51, 0.50)
        return [out]


class _FakeCv2:
    """Minimal cv2 stand-in: imdecode returns a preset crop, IMREAD_COLOR is a dummy flag."""

    IMREAD_COLOR = 1

    def __init__(self, crop_bgr: np.ndarray) -> None:
        self._crop_bgr = crop_bgr

    def imdecode(self, _buffer: np.ndarray, _flags: int) -> np.ndarray:
        return self._crop_bgr


def _drive_process_crops(
    worker: PoseWorker,
    frames: list[tuple[str, tuple[int, int, int, int], float]],
) -> list[dict[str, object]]:
    """Drive ``_process_crop_message`` once per ``(handedness, crop_box, ts)`` and capture emits."""
    emitted: list[dict[str, object]] = []
    worker._emit = emitted.append  # type: ignore[method-assign]

    pending: dict[str, object] = {}

    def fake_decode(
        _parts: list[bytes],
    ) -> tuple[bytes, str, float, float, tuple[int, int, int, int], int, int]:
        return (
            b"jpeg",
            pending["handedness"],  # type: ignore[index]
            _DECODE_CONFIDENCE,
            pending["ts"],  # type: ignore[index]
            pending["crop_box"],  # type: ignore[index]
            _FRAME_WIDTH,
            _FRAME_HEIGHT,
        )

    for handedness, crop_box, timestamp in frames:
        pending = {"handedness": handedness, "crop_box": crop_box, "ts": timestamp}
        worker._process_crop_message([b"jpeg"], fake_decode)
    return emitted


def _centered_crop_box(center_x: int, top: int) -> tuple[int, int, int, int]:
    """A square crop box of the standard crop size centered horizontally on ``center_x``."""
    half = CROP_SIZE // 2
    return (center_x - half, top, center_x + half, top + CROP_SIZE)


def test_infer_server_emits_learned_two_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    """A learned two-hand session injected on ``_two_hand_session`` reaches the emitted message.

    Matched-timestamp Left+Right pinching crops are driven through ``_process_crop_message``; the
    fake learned session argmaxes to ``two_hand_zoom_in`` and that verb must surface in the
    second-arriving hand's ``two_hand_interaction`` field.
    """
    import sys

    # A short two-hand window so the learned classifier fires after only two matched L+R pairs (one
    # frame vector is pushed per matched-timestamp pair, on the second-arriving hand).
    two_hand_seq_len = 2
    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=_COORD_DIM_2D,
        enable_control=False,
        two_hand_onnx_path="unused_two_hand.onnx",
        two_hand_seq_len=two_hand_seq_len,
    )
    worker._session = _PinchingSession(NUM_KEYPOINTS)
    # Inject the fake learned two-hand session via the pinned contract attribute name.
    worker._two_hand_session = _FakeTwoHandSession(_ZOOM_IN_INDEX)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, _CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    # Two matched-timestamp frames so the controller/session has a partner at the same ts.
    center_x = _FRAME_WIDTH // 2
    spread = 80
    ts_a, ts_b = _DECODE_TIMESTAMP, _DECODE_TIMESTAMP + 1.0
    frames = [
        ("Left", _centered_crop_box(center_x - spread, _CROP_TOP), ts_a),
        ("Right", _centered_crop_box(center_x + spread, _CROP_TOP), ts_a),
        ("Left", _centered_crop_box(center_x - spread, _CROP_TOP), ts_b),
        ("Right", _centered_crop_box(center_x + spread, _CROP_TOP), ts_b),
    ]
    emitted = _drive_process_crops(worker, frames)

    assert emitted, "no message was emitted"
    two_hand_messages = [m for m in emitted if "two_hand_interaction" in m]
    assert two_hand_messages, "no message carried a two_hand_interaction"
    final = two_hand_messages[-1]
    assert final["two_hand_interaction"] == "two_hand_zoom_in"
