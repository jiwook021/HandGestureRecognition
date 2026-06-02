"""Unit tests for the pose-worker pure helpers and sliding-window logic.

Targets ``src/inference/infer_server.py``:

* ``preprocess_crop`` — BGR uint8 [H, W, 3] -> float32 [3, S, S] in [0, 1] with BGR->RGB flip.
* ``postprocess_keypoints`` — raw [1, 21, D] or [21, D] -> flat list of length 21*D, row-major.
* ``PoseWorker._build_clip`` / ``_select_last_frame`` / ``infer`` — temporal sliding-window
  behaviour, exercised with a fake session so no ``onnxruntime`` is needed.

The module imports without ``onnxruntime`` / ``websockets`` (both lazy); these tests never call
``load_model()`` and never touch a real model.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.contracts import (
    CROP_SIZE,
    DYNAMIC_GESTURE_CLASSES,
    NUM_KEYPOINTS,
    ONNX_INPUT_NAME_DYNAMIC,
    ONNX_OUTPUT_NAME,
    ONNX_OUTPUT_NAME_DYNAMIC,
    build_keypoint_message,
)
from src.inference.infer_server import (
    PoseWorker,
    keypoints_xy_from_flat,
    postprocess_keypoints,
    preprocess_crop,
)

COORD_DIM_2D: int = 2
COORD_DIM_3D: int = 3
CHANNELS: int = 3

# Known frame placement reused across the message-emission tests (no magic numbers inline).
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
CROP_LEFT: int = 100
CROP_TOP: int = 50
CROP_RIGHT: int = 260
CROP_BOTTOM: int = 210
CROP_BOX: tuple[int, int, int, int] = (CROP_LEFT, CROP_TOP, CROP_RIGHT, CROP_BOTTOM)
FRAME_SIZE: tuple[int, int] = (FRAME_WIDTH, FRAME_HEIGHT)
DECODE_CONFIDENCE: float = 0.9
DECODE_TIMESTAMP: float = 123.0
CORE_KEYS: frozenset[str] = frozenset({"keypoints", "handedness", "confidence", "ts"})
POSITION_KEYS: frozenset[str] = frozenset(
    {"crop_left", "crop_top", "crop_right", "crop_bottom", "frame_width", "frame_height"}
)


def test_module_imports_without_onnxruntime_or_websockets() -> None:
    """The pose-worker module must import without onnxruntime / websockets (lazy imports)."""
    import src.inference.infer_server as infer_module

    assert hasattr(infer_module, "preprocess_crop")
    assert hasattr(infer_module, "postprocess_keypoints")
    assert hasattr(infer_module, "PoseWorker")


# ------------------------------------------------------------------------------------------- #
# preprocess_crop                                                                             #
# ------------------------------------------------------------------------------------------- #
def test_preprocess_crop_shape_dtype_range() -> None:
    """A valid BGR crop produces a float32 [3, S, S] tensor in [0, 1]."""
    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 128, dtype=np.uint8)
    out = preprocess_crop(crop_bgr)

    assert out.shape == (CHANNELS, CROP_SIZE, CROP_SIZE)
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_preprocess_crop_bgr_to_rgb_flip() -> None:
    """Channel order is reversed BGR->RGB and values are normalized by 255."""
    # Distinct per-channel constants so the flip is observable (uniform would hide it).
    blue, green, red = 10, 20, 30
    crop_bgr = np.zeros((CROP_SIZE, CROP_SIZE, CHANNELS), dtype=np.uint8)
    crop_bgr[:, :, 0] = blue
    crop_bgr[:, :, 1] = green
    crop_bgr[:, :, 2] = red

    out = preprocess_crop(crop_bgr)  # CHW, RGB

    # After flip, channel 0 is R, channel 1 is G, channel 2 is B.
    assert np.allclose(out[0], red / 255.0)
    assert np.allclose(out[1], green / 255.0)
    assert np.allclose(out[2], blue / 255.0)


def test_preprocess_crop_rejects_wrong_channels() -> None:
    """A non-3-channel crop raises ``ValueError``."""
    bad = np.zeros((CROP_SIZE, CROP_SIZE, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"\[H, W, 3\]"):
        preprocess_crop(bad)


def test_preprocess_crop_rejects_wrong_size() -> None:
    """A crop whose side length differs from CROP_SIZE raises ``ValueError``."""
    bad = np.zeros((CROP_SIZE + 1, CROP_SIZE, CHANNELS), dtype=np.uint8)
    with pytest.raises(ValueError, match=f"{CROP_SIZE}x{CROP_SIZE}"):
        preprocess_crop(bad)


# ------------------------------------------------------------------------------------------- #
# postprocess_keypoints                                                                       #
# ------------------------------------------------------------------------------------------- #
def test_postprocess_keypoints_batched_2d() -> None:
    """A [1, 21, 2] output flattens to a length-42 row-major list."""
    raw = np.arange(NUM_KEYPOINTS * COORD_DIM_2D, dtype=np.float32).reshape(
        1, NUM_KEYPOINTS, COORD_DIM_2D
    )
    flat = postprocess_keypoints(raw, COORD_DIM_2D)

    assert isinstance(flat, list)
    assert len(flat) == NUM_KEYPOINTS * COORD_DIM_2D
    # Row-major: keypoint 0's coords first, then keypoint 1's, ...
    assert flat == [float(v) for v in range(NUM_KEYPOINTS * COORD_DIM_2D)]


def test_postprocess_keypoints_unbatched_3d() -> None:
    """A [21, 3] output flattens to a length-63 row-major list."""
    raw = np.arange(NUM_KEYPOINTS * COORD_DIM_3D, dtype=np.float32).reshape(
        NUM_KEYPOINTS, COORD_DIM_3D
    )
    flat = postprocess_keypoints(raw, COORD_DIM_3D)

    assert len(flat) == NUM_KEYPOINTS * COORD_DIM_3D
    assert all(isinstance(v, float) for v in flat)


def test_postprocess_keypoints_rejects_bad_coord_dim() -> None:
    """A coord_dim outside [2, 3] raises ``ValueError``."""
    raw = np.zeros((NUM_KEYPOINTS, COORD_DIM_2D), dtype=np.float32)
    with pytest.raises(ValueError, match="coord_dim"):
        postprocess_keypoints(raw, 4)


def test_postprocess_keypoints_rejects_unreducible_shape() -> None:
    """An output that cannot reduce to [21, D] raises ``ValueError``."""
    raw = np.zeros((NUM_KEYPOINTS, COORD_DIM_3D), dtype=np.float32)  # D=3 but coord_dim=2
    with pytest.raises(ValueError, match="must reduce to"):
        postprocess_keypoints(raw, COORD_DIM_2D)


# ------------------------------------------------------------------------------------------- #
# Sliding-window logic (pure, no onnxruntime)                                                 #
# ------------------------------------------------------------------------------------------- #
def _make_worker(*, temporal: bool, seq_len: int = 4) -> PoseWorker:
    """Build a PoseWorker without loading a model (onnx_path is never opened here)."""
    return PoseWorker(
        onnx_path="unused.onnx",
        temporal=temporal,
        seq_len=seq_len,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
    )


def _fake_chw(value: float) -> np.ndarray:
    """A [3, S, S] CHW crop filled with a single value, to track which frame is which."""
    return np.full((CHANNELS, CROP_SIZE, CROP_SIZE), value, dtype=np.float32)


def test_build_clip_left_pads_with_first_frame() -> None:
    """Before the window fills, the clip is left-padded by repeating the first frame seen."""
    seq_len = 4
    worker = _make_worker(temporal=True, seq_len=seq_len)

    frame_a = _fake_chw(1.0)
    clip = worker._build_clip(frame_a)  # only one real frame so far

    assert clip.shape == (1, seq_len, CHANNELS, CROP_SIZE, CROP_SIZE)
    # All padded timesteps and the single real frame are 'A' (the first frame).
    for t in range(seq_len):
        assert np.allclose(clip[0, t], 1.0)


def test_build_clip_pads_then_keeps_last_real() -> None:
    """After A then B with seq_len=4, the clip is [A, A, A, B] (left-pad with first, last is B)."""
    seq_len = 4
    worker = _make_worker(temporal=True, seq_len=seq_len)

    worker._build_clip(_fake_chw(1.0))  # A
    clip = worker._build_clip(_fake_chw(2.0))  # B

    assert clip.shape == (1, seq_len, CHANNELS, CROP_SIZE, CROP_SIZE)
    # First seq_len-1 timesteps are the padded first frame (A); the last is B.
    for t in range(seq_len - 1):
        assert np.allclose(clip[0, t], 1.0)
    assert np.allclose(clip[0, seq_len - 1], 2.0)


def test_build_clip_full_window_no_padding() -> None:
    """Once seq_len real frames are seen, the clip is exactly those frames in order, no padding."""
    seq_len = 3
    worker = _make_worker(temporal=True, seq_len=seq_len)

    for value in (1.0, 2.0, 3.0):
        clip = worker._build_clip(_fake_chw(value))

    assert clip.shape == (1, seq_len, CHANNELS, CROP_SIZE, CROP_SIZE)
    assert np.allclose(clip[0, 0], 1.0)
    assert np.allclose(clip[0, 1], 2.0)
    assert np.allclose(clip[0, 2], 3.0)


def test_select_last_frame_temporal_takes_last_timestep() -> None:
    """For a temporal [B, T, 21, D] output, only the last timestep is selected -> [B, 21, D]."""
    seq_len = 4
    worker = _make_worker(temporal=True, seq_len=seq_len)
    # raw[0, t] is filled with t so the selected (last) timestep is identifiable.
    raw = np.zeros((1, seq_len, NUM_KEYPOINTS, COORD_DIM_2D), dtype=np.float32)
    for t in range(seq_len):
        raw[0, t] = float(t)

    selected = worker._select_last_frame(raw)

    assert selected.shape == (1, NUM_KEYPOINTS, COORD_DIM_2D)
    assert np.allclose(selected, float(seq_len - 1))


def test_select_last_frame_cnn_passthrough() -> None:
    """A CNN [B, 21, D] output (no time axis) is returned unchanged."""
    worker = _make_worker(temporal=False)
    raw = np.arange(NUM_KEYPOINTS * COORD_DIM_2D, dtype=np.float32).reshape(
        1, NUM_KEYPOINTS, COORD_DIM_2D
    )
    selected = worker._select_last_frame(raw)
    assert np.array_equal(selected, raw)


class _FakeSession:
    """Minimal stand-in for an onnxruntime InferenceSession.

    ``run`` ignores the feed and returns a fixed [1, T, 21, D] (temporal) or [1, 21, D] (cnn)
    array so ``infer`` can be exercised end-to-end without onnxruntime or a real model.
    """

    def __init__(self, output: np.ndarray) -> None:
        self._output = output
        self.last_feed: dict[str, np.ndarray] | None = None

    def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_feed = feed
        assert output_names == [ONNX_OUTPUT_NAME]
        return [self._output]


def test_infer_temporal_emits_last_frame_keypoints() -> None:
    """``infer`` with a fake temporal session feeds a [1,T,C,S,S] clip and emits the last frame."""
    seq_len = 4
    worker = _make_worker(temporal=True, seq_len=seq_len)
    # Fake temporal output: timestep t filled with t; last timestep -> all == seq_len-1.
    fake_output = np.zeros((1, seq_len, NUM_KEYPOINTS, COORD_DIM_2D), dtype=np.float32)
    for t in range(seq_len):
        fake_output[0, t] = float(t)
    session = _FakeSession(fake_output)
    worker._session = session  # bypass load_model(); inject the fake session directly

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    keypoints = worker.infer(crop_bgr)

    # Last timestep selected -> every value is seq_len - 1.
    assert len(keypoints) == NUM_KEYPOINTS * COORD_DIM_2D
    assert all(v == float(seq_len - 1) for v in keypoints)
    # The fed clip carried the temporal input shape [1, T, C, S, S].
    assert session.last_feed is not None
    (fed_array,) = session.last_feed.values()
    assert fed_array.shape == (1, seq_len, CHANNELS, CROP_SIZE, CROP_SIZE)


def test_infer_cnn_single_frame() -> None:
    """``infer`` with a fake CNN session feeds a [1,C,S,S] crop and emits its keypoints."""
    worker = _make_worker(temporal=False)
    fake_output = np.arange(NUM_KEYPOINTS * COORD_DIM_2D, dtype=np.float32).reshape(
        1, NUM_KEYPOINTS, COORD_DIM_2D
    )
    session = _FakeSession(fake_output)
    worker._session = session

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 200, dtype=np.uint8)
    keypoints = worker.infer(crop_bgr)

    assert len(keypoints) == NUM_KEYPOINTS * COORD_DIM_2D
    assert keypoints == [float(v) for v in range(NUM_KEYPOINTS * COORD_DIM_2D)]
    assert session.last_feed is not None
    (fed_array,) = session.last_feed.values()
    assert fed_array.shape == (1, CHANNELS, CROP_SIZE, CROP_SIZE)


def test_infer_without_loaded_model_raises() -> None:
    """Calling ``infer`` before a session is set raises ``RuntimeError``."""
    worker = _make_worker(temporal=False)
    crop_bgr = np.zeros((CROP_SIZE, CROP_SIZE, CHANNELS), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="model not loaded"):
        worker.infer(crop_bgr)


# ------------------------------------------------------------------------------------------- #
# keypoints_xy_from_flat helper                                                               #
# ------------------------------------------------------------------------------------------- #
def test_keypoints_xy_from_flat_2d() -> None:
    """A length-42 flat list reshapes to a [21, 2] (x, y) array, row-major."""
    flat = [float(v) for v in range(NUM_KEYPOINTS * COORD_DIM_2D)]
    grid = keypoints_xy_from_flat(flat, COORD_DIM_2D)

    assert grid.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert grid[0, 0] == 0.0
    assert grid[0, 1] == 1.0
    assert grid[1, 0] == 2.0


def test_keypoints_xy_from_flat_3d_drops_z() -> None:
    """For coord_dim 3 the trailing z is dropped, keeping only (x, y)."""
    flat = [float(v) for v in range(NUM_KEYPOINTS * COORD_DIM_3D)]
    grid = keypoints_xy_from_flat(flat, COORD_DIM_3D)

    assert grid.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    # First keypoint is (0, 1, 2) -> (x, y) == (0, 1); z dropped.
    assert grid[0, 0] == 0.0
    assert grid[0, 1] == 1.0
    assert grid[1, 0] == 3.0  # second keypoint x


def test_keypoints_xy_from_flat_rejects_bad_length() -> None:
    """A flat list whose length is inconsistent with coord_dim raises ``ValueError``."""
    with pytest.raises(ValueError, match="length"):
        keypoints_xy_from_flat([0.0, 1.0, 2.0], COORD_DIM_2D)


# ------------------------------------------------------------------------------------------- #
# Left-hand mirror                                                                            #
# ------------------------------------------------------------------------------------------- #
def test_infer_left_mirror_unflips_x() -> None:
    """A 'Left' crop returns keypoints whose x is (1 - x) of the same crop fed as 'Right'.

    The fake session ignores its input and returns fixed keypoints, so the only difference between
    the Right and Left calls is the un-mirror of x that ``infer`` applies for left hands. y stays.
    """
    worker = _make_worker(temporal=False)
    # Fixed keypoints with distinct x and y so the mirror (x only) is observable.
    fixed = np.zeros((1, NUM_KEYPOINTS, COORD_DIM_2D), dtype=np.float32)
    for k in range(NUM_KEYPOINTS):
        fixed[0, k, 0] = 0.1 + 0.01 * k  # x
        fixed[0, k, 1] = 0.2 + 0.01 * k  # y
    worker._session = _FakeSession(fixed)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    right = worker.infer(crop_bgr, "Right")
    left = worker.infer(crop_bgr, "Left")

    # x (index 0, 2, 4, ...) is un-mirrored: left_x == 1 - right_x; y (1, 3, ...) is unchanged.
    for index in range(0, len(right), COORD_DIM_2D):
        assert left[index] == pytest.approx(1.0 - right[index])
        assert left[index + 1] == pytest.approx(right[index + 1])


def test_infer_left_default_handedness_is_right() -> None:
    """Existing callers (no handedness arg) get the un-mirrored Right-hand path."""
    worker = _make_worker(temporal=False)
    fixed = np.zeros((1, NUM_KEYPOINTS, COORD_DIM_2D), dtype=np.float32)
    fixed[0, 0, 0] = 0.3
    worker._session = _FakeSession(fixed)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    default = worker.infer(crop_bgr)
    explicit_right = worker.infer(crop_bgr, "Right")

    assert default == explicit_right
    assert default[0] == pytest.approx(0.3)  # not mirrored


# ------------------------------------------------------------------------------------------- #
# Per-hand independence                                                                       #
# ------------------------------------------------------------------------------------------- #
def test_per_hand_clip_windows_are_independent() -> None:
    """Feeding Left then Right keeps separate temporal pose windows (no cross-contamination)."""
    worker = _make_worker(temporal=True, seq_len=4)

    worker._build_clip(_fake_chw(1.0), "Right")
    worker._build_clip(_fake_chw(2.0), "Left")

    assert set(worker._clip_windows) == {"Right", "Left"}
    assert len(worker._clip_windows["Right"]) == 1
    assert len(worker._clip_windows["Left"]) == 1
    assert np.allclose(worker._clip_windows["Right"][0], 1.0)
    assert np.allclose(worker._clip_windows["Left"][0], 2.0)


def test_per_hand_dynamic_windows_are_independent() -> None:
    """Left and Right dynamic keypoint windows accumulate separately."""
    seq_len = 3
    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
        dynamic_seq_len=seq_len,
    )
    # Dynamic recognizer enabled via an injected fake session that always picks class index 1.
    logits = np.full(len(DYNAMIC_GESTURE_CLASSES), -10.0, dtype=np.float32)
    logits[1] = 10.0
    worker._dynamic_session = _FakeDynamicSession(logits)

    grid = np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    # Two Right frames, one Left frame -> Right window has 2, Left has 1, neither full (seq_len 3).
    assert worker.infer_dynamic_gesture(grid, "Right") is None
    assert worker.infer_dynamic_gesture(grid, "Right") is None
    assert worker.infer_dynamic_gesture(grid, "Left") is None

    assert len(worker._dynamic_windows["Right"]) == 2
    assert len(worker._dynamic_windows["Left"]) == 1

    # The third Right frame fills the Right window -> a prediction (class index 1) fires.
    result = worker.infer_dynamic_gesture(grid, "Right")
    assert result is not None
    name, confidence = result
    assert name == DYNAMIC_GESTURE_CLASSES[1]
    assert confidence == pytest.approx(1.0, abs=1e-3)


def test_per_hand_interaction_detectors_are_independent() -> None:
    """Left and Right keep separate SingleHandInteractionDetector instances and trajectories."""
    from src.interaction.pinch_detector import SingleHandInteractionDetector

    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
    )
    grid = np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    pinch_point = (float(CROP_LEFT), float(CROP_TOP))

    worker.detect_interaction(grid, "Right", pinch_point, FRAME_SIZE)
    worker.detect_interaction(grid, "Left", pinch_point, FRAME_SIZE)

    assert set(worker._interaction_detectors) == {"Right", "Left"}
    assert worker._interaction_detectors["Right"] is not worker._interaction_detectors["Left"]
    assert isinstance(worker._interaction_detectors["Right"], SingleHandInteractionDetector)


# ------------------------------------------------------------------------------------------- #
# _process_crop_message: interaction + dynamic + backward-compat                              #
# ------------------------------------------------------------------------------------------- #
class _FakeDynamicSession:
    """Fake dynamic-gesture session: ignores the clip and returns fixed [num_classes] logits."""

    def __init__(self, logits: np.ndarray) -> None:
        self._logits = logits
        self.last_feed: dict[str, np.ndarray] | None = None

    def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_feed = feed
        assert output_names == [ONNX_OUTPUT_NAME_DYNAMIC]
        assert ONNX_INPUT_NAME_DYNAMIC in feed
        return [self._logits[np.newaxis, ...]]


class _FakeCv2:
    """Minimal cv2 stand-in: imdecode returns a preset crop, IMREAD_COLOR is a dummy flag."""

    IMREAD_COLOR = 1

    def __init__(self, crop_bgr: np.ndarray) -> None:
        self._crop_bgr = crop_bgr

    def imdecode(self, _buffer: np.ndarray, _flags: int) -> np.ndarray:
        return self._crop_bgr


class _PinchingSession:
    """Fake pose session whose thumb/index tips stay pinched (crop distance well below threshold).

    The crop-relative keypoints are held FIXED every call, so the frame-space pinch point only
    moves when the caller varies ``crop_box`` across frames — which is exactly how a drag is driven
    now that the interaction set is measured in FRAME space.
    """

    def __init__(self, num_keypoints: int) -> None:
        from src.interaction.pinch_detector import INDEX_TIP_INDEX, THUMB_TIP_INDEX

        self._num_keypoints = num_keypoints
        self._thumb = THUMB_TIP_INDEX
        self._index = INDEX_TIP_INDEX

    def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert output_names == [ONNX_OUTPUT_NAME]
        out = np.full((1, self._num_keypoints, COORD_DIM_2D), 0.5, dtype=np.float32)
        # Thumb and index tips ~0.01 apart (< pinch_threshold 0.12): the hand reads as pinching.
        out[0, self._thumb] = (0.50, 0.50)
        out[0, self._index] = (0.51, 0.50)
        return [out]


def _shifted_crop_box(
    crop_box: tuple[int, int, int, int], dx: int
) -> tuple[int, int, int, int]:
    """Translate a ``(left, top, right, bottom)`` crop box right by ``dx`` pixels."""
    left, top, right, bottom = crop_box
    return (left + dx, top, right + dx, bottom)


def _centered_crop_box(center_x: int, top: int) -> tuple[int, int, int, int]:
    """A square crop box of the standard size centered horizontally on ``center_x`` at ``top``."""
    side = CROP_RIGHT - CROP_LEFT
    half = side // 2
    return (center_x - half, top, center_x + half, top + side)


def _drive_process_crop(worker: PoseWorker, num_frames: int, handedness: str) -> dict[str, object]:
    """Drive ``_process_crop_message`` ``num_frames`` times and capture the last emitted message."""
    emitted = _drive_process_crops(
        worker,
        [(handedness, CROP_BOX, DECODE_TIMESTAMP)] * num_frames,
    )
    assert emitted, "no message was emitted"
    return emitted[-1]


def _drive_process_crops(
    worker: PoseWorker,
    frames: list[tuple[str, tuple[int, int, int, int], float]],
) -> list[dict[str, object]]:
    """Drive ``_process_crop_message`` once per ``(handedness, crop_box, ts)`` and capture emits.

    Returns every emitted message in order so two-hand tests can inspect the second-arriving
    hand's payload. ``decode_crop_message`` is faked to return the NEW 7-tuple
    ``(crop_bytes, handedness, confidence, ts, crop_box, frame_width, frame_height)``.
    """
    emitted: list[dict[str, object]] = []
    worker._emit = emitted.append  # type: ignore[method-assign]

    pending: dict[str, tuple[int, int, int, int] | float | str] = {}

    def fake_decode(
        _parts: list[bytes],
    ) -> tuple[bytes, str, float, float, tuple[int, int, int, int], int, int]:
        return (
            b"jpeg",
            pending["handedness"],  # type: ignore[index]
            DECODE_CONFIDENCE,
            pending["ts"],  # type: ignore[index]
            pending["crop_box"],  # type: ignore[index]
            FRAME_WIDTH,
            FRAME_HEIGHT,
        )

    for handedness, crop_box, timestamp in frames:
        pending = {"handedness": handedness, "crop_box": crop_box, "ts": timestamp}
        worker._process_crop_message([b"jpeg"], fake_decode)
    return emitted


def test_process_crop_carries_frame_position(monkeypatch: pytest.MonkeyPatch) -> None:
    """The emitted message carries the hand's crop_box + frame size from the decoded wire."""
    import sys

    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
        enable_interaction=False,
    )
    fixed = np.full((1, NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    worker._session = _FakeSession(fixed)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    message = _drive_process_crop(worker, 1, "Right")

    # Position keys are derived verbatim from the known decoded crop_box + frame size.
    assert message["crop_left"] == CROP_LEFT
    assert message["crop_top"] == CROP_TOP
    assert message["crop_right"] == CROP_RIGHT
    assert message["crop_bottom"] == CROP_BOTTOM
    assert message["frame_width"] == FRAME_WIDTH
    assert message["frame_height"] == FRAME_HEIGHT


def test_process_crop_emits_single_hand_drag(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pinched hand whose crop_box slides across frames produces a single-hand drag."""
    import sys

    from src.interaction.pinch_detector import SingleHandInteractionDetector

    window = 4
    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
    )
    worker._session = _PinchingSession(NUM_KEYPOINTS)
    # Small window so a short sweep crosses the drag threshold quickly.
    worker._interaction_detectors["Right"] = SingleHandInteractionDetector(window_frames=window)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    # Slide the crop_box right by a large step each frame so the frame-space pinch point translates
    # well past drag_threshold (0.04 of the ~800px diagonal) while the pinch is held.
    step = 60
    frames = [
        ("Right", _shifted_crop_box(CROP_BOX, dx * step), DECODE_TIMESTAMP + dx)
        for dx in range(window)
    ]
    emitted = _drive_process_crops(worker, frames)

    assert emitted, "no message was emitted"
    message = emitted[-1]
    assert str(message["interaction"]).startswith(("drag", "tap", "double_tap", "hold"))
    assert message["interaction"] == "drag"
    assert isinstance(message["interaction_value"], float)


def test_process_crop_emits_two_hand_zoom(monkeypatch: pytest.MonkeyPatch) -> None:
    """Left+Right crops sharing a timestamp, both pinching and separating, give a two-hand zoom."""
    import sys

    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
    )
    worker._session = _PinchingSession(NUM_KEYPOINTS)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    # Two frames (>= MIN_FRAMES_FOR_DELTA). Each frame: Left then Right share a timestamp; the hands
    # separate symmetrically about a fixed center so the midpoint is stationary (isolates zoom from
    # pan). Separation grows by 2*spread px between frames, clearing zoom_threshold (0.03*diagonal).
    center_x = FRAME_WIDTH // 2
    base_spread = 40
    grow = 120

    def left_box(spread: int) -> tuple[int, int, int, int]:
        return _centered_crop_box(center_x - spread, CROP_TOP)

    def right_box(spread: int) -> tuple[int, int, int, int]:
        return _centered_crop_box(center_x + spread, CROP_TOP)

    ts_a, ts_b = DECODE_TIMESTAMP, DECODE_TIMESTAMP + 1.0
    frames = [
        ("Left", left_box(base_spread), ts_a),
        ("Right", right_box(base_spread), ts_a),
        ("Left", left_box(base_spread + grow), ts_b),
        ("Right", right_box(base_spread + grow), ts_b),
    ]
    emitted = _drive_process_crops(worker, frames)

    # The second-arriving hand (the final Right) carries the fused two-hand verb.
    assert emitted, "no message was emitted"
    two_hand_messages = [m for m in emitted if "two_hand_interaction" in m]
    assert two_hand_messages, "no message carried a two_hand_interaction"
    final = two_hand_messages[-1]
    assert str(final["two_hand_interaction"]).startswith("two_hand_")
    assert final["two_hand_interaction"] == "two_hand_zoom_in"
    assert isinstance(final["two_hand_value"], float)


def test_process_crop_backward_compatible_core_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Interaction disabled + no gesture/dynamic: the 4 core keys are present, no interaction keys.

    The frame-placement keys (crop_box + frame size) are now ALWAYS useful and additive, so they
    appear too; the assertion is a SUBSET check on the core keys plus the absence of every
    interaction / gesture field.
    """
    import sys

    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
        enable_interaction=False,
    )
    fixed = np.full((1, NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    worker._session = _FakeSession(fixed)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    message = _drive_process_crop(worker, 1, "Right")

    # Core keys present (subset) and position keys additively present.
    assert CORE_KEYS.issubset(message)
    assert POSITION_KEYS.issubset(message)
    # No gesture / dynamic / interaction / two-hand keys when those paths are disabled.
    for absent in (
        "gesture",
        "gesture_confidence",
        "dynamic_gesture",
        "dynamic_gesture_confidence",
        "interaction",
        "interaction_value",
        "two_hand_interaction",
        "two_hand_value",
    ):
        assert absent not in message


def test_process_crop_emits_dynamic_gesture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the dynamic window fills, the emitted message carries dynamic_gesture + confidence."""
    import sys

    seq_len = 3
    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
        enable_interaction=False,
        dynamic_seq_len=seq_len,
    )
    fixed = np.full((1, NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    worker._session = _FakeSession(fixed)
    logits = np.full(len(DYNAMIC_GESTURE_CLASSES), -10.0, dtype=np.float32)
    logits[2] = 10.0  # force argmax to class index 2
    worker._dynamic_session = _FakeDynamicSession(logits)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    message = _drive_process_crop(worker, seq_len, "Right")

    assert message["dynamic_gesture"] == DYNAMIC_GESTURE_CLASSES[2]
    assert isinstance(message["dynamic_gesture_confidence"], float)


# ------------------------------------------------------------------------------------------- #
# Selectable live pose provider + per-hand temporal smoothing                                 #
# ------------------------------------------------------------------------------------------- #
class _FakeLiveProvider:
    """Fake live pose provider: returns fixed crop-relative keypoints (+ optional z), ignoring crop.

    Stands in for MediaPipe so the provider-selectable path through
    ``_process_crop_message`` is exercised without any heavy model. ``predict_crop`` returns the
    SAME ``[21, 2]`` every call so the smoother's convergence can be asserted; ``keypoints_z`` is
    returned verbatim when supplied.
    """

    def __init__(
        self, keypoints_xy: np.ndarray, keypoints_z: np.ndarray | None = None
    ) -> None:
        self._keypoints_xy = np.asarray(keypoints_xy, dtype=np.float32)
        self._keypoints_z = keypoints_z
        self.calls = 0

    def predict_crop(
        self, _crop_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        self.calls += 1
        return self._keypoints_xy.copy(), self._keypoints_z


def _flat_fill(value: float) -> list[float]:
    """A flat keypoint forward returning every (x, y) coordinate equal to ``value``."""
    return [value] * (NUM_KEYPOINTS * COORD_DIM_2D)


def test_build_pose_provider_cnn_returns_predict_crop() -> None:
    """The factory returns a cnn provider exposing predict_crop that wraps the forward callable."""
    from src.inference.pose_providers import build_pose_provider

    forward_calls: list[np.ndarray] = []

    def forward_fn(crop_bgr: np.ndarray) -> list[float]:
        forward_calls.append(crop_bgr)
        return _flat_fill(0.25)

    provider = build_pose_provider(
        "cnn", onnx_path="unused.onnx", coord_dim=COORD_DIM_2D, temporal=False, seq_len=4,
        forward_fn=forward_fn,
    )
    assert hasattr(provider, "predict_crop")

    crop_bgr = np.zeros((CROP_SIZE, CROP_SIZE, CHANNELS), dtype=np.uint8)
    keypoints_xy, keypoints_z = provider.predict_crop(crop_bgr)

    assert keypoints_xy.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert keypoints_z is None  # the cnn provider carries no depth channel
    assert np.allclose(keypoints_xy, 0.25)
    assert len(forward_calls) == 1


def test_build_pose_provider_cnn_requires_forward_fn() -> None:
    """The cnn provider cannot be built without the worker's forward callable."""
    from src.inference.pose_providers import build_pose_provider

    with pytest.raises(ValueError, match="forward_fn"):
        build_pose_provider(
            "cnn", onnx_path="unused.onnx", coord_dim=COORD_DIM_2D, temporal=False, seq_len=4,
        )


def test_build_pose_provider_rejects_unknown_name() -> None:
    """An unknown provider name is rejected by the factory."""
    from src.inference.pose_providers import build_pose_provider

    with pytest.raises(ValueError, match="unknown pose provider"):
        build_pose_provider(
            "bogus", onnx_path="unused.onnx", coord_dim=COORD_DIM_2D, temporal=False, seq_len=4,
        )


def test_pose_providers_module_imports_without_heavy_deps() -> None:
    """The pose-providers module imports without onnxruntime / mediapipe / cv2 present.

    Checked in a FRESH interpreter (subprocess) because the rest of this session may already have
    imported those heavy modules transitively; the guarantee under test is that importing
    ``pose_providers`` (and ``infer_server``) pulls none of them.
    """
    import subprocess
    import sys

    heavy = ("onnxruntime", "mediapipe", "cv2", "torch", "websockets", "zmq")
    probe = (
        "import sys\n"
        "import src.inference.pose_providers as providers_module\n"
        "import src.inference.infer_server\n"
        "assert hasattr(providers_module, 'build_pose_provider')\n"
        f"leaked = [m for m in {heavy!r} if m in sys.modules]\n"
        "assert not leaked, leaked\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def _make_external_worker(
    provider: _FakeLiveProvider, *, enable_smoothing: bool, provider_name: str = "mediapipe"
) -> PoseWorker:
    """A worker wired to a fake external (non-cnn) provider, interaction off, control off."""
    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
        enable_interaction=False,
        pose_provider=provider_name,
        enable_smoothing=enable_smoothing,
    )
    worker._pose_provider = provider  # bypass load_model(); inject the fake provider directly
    return worker


def test_external_provider_keypoints_flow_through_process_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fake external provider's fixed keypoints reach the emitted message (core keys intact)."""
    import sys

    fixed_xy = np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.3, dtype=np.float32)
    provider = _FakeLiveProvider(fixed_xy)
    worker = _make_external_worker(provider, enable_smoothing=False)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    message = _drive_process_crop(worker, 1, "Right")

    assert provider.calls == 1
    assert CORE_KEYS.issubset(message)
    keypoints = message["keypoints"]
    assert len(keypoints) == NUM_KEYPOINTS * COORD_DIM_2D
    # No smoothing: the emitted keypoints equal the provider's fixed output exactly.
    assert all(value == pytest.approx(0.3) for value in keypoints)


def test_smoothing_lags_a_moving_keypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """With smoothing ON, a jump from frame A to B emits a value strictly BETWEEN A and B (lag)."""
    import sys

    value_a = 0.2
    value_b = 0.8
    provider = _FakeLiveProvider(np.full((NUM_KEYPOINTS, COORD_DIM_2D), value_a, dtype=np.float32))
    worker = _make_external_worker(provider, enable_smoothing=True)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    # Frame A at ts0 (first frame -> identity), then frame B at a later ts.
    messages = _drive_process_crops(
        worker,
        [("Right", CROP_BOX, DECODE_TIMESTAMP)],
    )
    first = messages[-1]["keypoints"]
    assert all(v == pytest.approx(value_a) for v in first)  # first frame returned unchanged

    # Now move the provider's output to B and feed a SECOND, later frame.
    provider._keypoints_xy = np.full(
        (NUM_KEYPOINTS, COORD_DIM_2D), value_b, dtype=np.float32
    )
    messages = _drive_process_crops(worker, [("Right", CROP_BOX, DECODE_TIMESTAMP + 1.0)])
    smoothed_b = messages[-1]["keypoints"]

    # Every coordinate lags: strictly between A and B, and not equal to the raw B.
    for value in smoothed_b:
        assert value_a < value < value_b
        assert value != pytest.approx(value_b)


def test_no_smoothing_passes_keypoints_through(monkeypatch: pytest.MonkeyPatch) -> None:
    """With --no-smoothing, the same A->B jump emits the raw B exactly (no lag)."""
    import sys

    value_a = 0.2
    value_b = 0.8
    provider = _FakeLiveProvider(np.full((NUM_KEYPOINTS, COORD_DIM_2D), value_a, dtype=np.float32))
    worker = _make_external_worker(provider, enable_smoothing=False)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    _drive_process_crops(worker, [("Right", CROP_BOX, DECODE_TIMESTAMP)])
    provider._keypoints_xy = np.full(
        (NUM_KEYPOINTS, COORD_DIM_2D), value_b, dtype=np.float32
    )
    messages = _drive_process_crops(worker, [("Right", CROP_BOX, DECODE_TIMESTAMP + 1.0)])
    raw_b = messages[-1]["keypoints"]

    assert all(value == pytest.approx(value_b) for value in raw_b)


def test_smoothing_is_per_hand_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Left and Right keep independent smoother state (a left frame never seeds the right)."""
    import sys

    # x = 0.5 so the left-hand mirror (x -> 1 - x) is a no-op and the identity check is clean.
    provider = _FakeLiveProvider(np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32))
    worker = _make_external_worker(provider, enable_smoothing=True)

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    _drive_process_crops(worker, [("Right", CROP_BOX, DECODE_TIMESTAMP)])
    # A brand-new Left hand's FIRST frame is identity regardless of the Right history.
    messages = _drive_process_crops(worker, [("Left", CROP_BOX, DECODE_TIMESTAMP)])
    left_first = messages[-1]["keypoints"]
    assert all(v == pytest.approx(0.5) for v in left_first)
    # Independent, distinct smoother objects per hand.
    assert "Left" in worker._smoothers and "Right" in worker._smoothers
    assert worker._smoothers["Left"] is not worker._smoothers["Right"]


def test_z_hook_passed_to_detector_when_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the provider returns z and add_frame accepts keypoints_z, the depth reaches it."""
    import sys

    from src.interaction.pinch_detector import SingleHandInteractionDetector

    captured: dict[str, object] = {}

    class _ZAwareDetector(SingleHandInteractionDetector):
        def add_frame(  # type: ignore[override]
            self,
            keypoints_xy: np.ndarray,
            pinch_point_frame: tuple[float, float],
            frame_size: tuple[int, int],
            keypoints_z: np.ndarray | None = None,
        ) -> None:
            captured["keypoints_z"] = keypoints_z
            super().add_frame(keypoints_xy, pinch_point_frame, frame_size)

    fixed_xy = np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    fixed_z = np.linspace(0.0, 1.0, NUM_KEYPOINTS, dtype=np.float32)
    provider = _FakeLiveProvider(fixed_xy, keypoints_z=fixed_z)
    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
        enable_interaction=True,
        pose_provider="mediapipe",
        enable_smoothing=False,
    )
    worker._pose_provider = provider
    worker._interaction_detectors["Right"] = _ZAwareDetector()

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    _drive_process_crops(worker, [("Right", CROP_BOX, DECODE_TIMESTAMP)])

    assert "keypoints_z" in captured
    assert captured["keypoints_z"] is not None
    assert np.allclose(np.asarray(captured["keypoints_z"]), fixed_z)


def test_z_hook_skipped_when_detector_lacks_param(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stock detector without the keypoints_z param is called the legacy way (no crash)."""
    import sys

    class _LegacyDetector:
        """A detector whose add_frame predates the keypoints_z param (2D-only)."""

        is_pinching: bool = False
        pinch_point: tuple[float, float] | None = None

        def add_frame(
            self,
            keypoints_xy: np.ndarray,
            pinch_point_frame: tuple[float, float],
            frame_size: tuple[int, int],
        ) -> None:
            return None

        def detect(self) -> tuple[str, float]:
            return ("none", 0.0)

    fixed_xy = np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    fixed_z = np.zeros(NUM_KEYPOINTS, dtype=np.float32)
    provider = _FakeLiveProvider(fixed_xy, keypoints_z=fixed_z)
    worker = PoseWorker(
        onnx_path="unused.onnx",
        temporal=False,
        coord_dim=COORD_DIM_2D,
        enable_control=False,
        enable_interaction=True,
        pose_provider="mediapipe",
        enable_smoothing=False,
    )
    worker._pose_provider = provider
    worker._interaction_detectors["Right"] = _LegacyDetector()

    crop_bgr = np.full((CROP_SIZE, CROP_SIZE, CHANNELS), 64, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2(crop_bgr))

    # Stock add_frame has no keypoints_z -> the worker must fall back to the 2D call without error.
    messages = _drive_process_crops(worker, [("Right", CROP_BOX, DECODE_TIMESTAMP)])
    assert messages, "no message emitted"
    assert worker._detector_accepts_z is False


# --------------------------------------------------------------------------------------------- #
# _emit non-finite guard (NaN/Inf must never poison the WebSocket JSON)                          #
# --------------------------------------------------------------------------------------------- #
# A bare ``NaN`` / ``Infinity`` token (json.dumps default) is rejected by the browser's strict
# ``JSON.parse``, silently dropping the whole frame — and the hand skeleton with it. ``_emit``
# guards against this: un-drawable non-finite keypoints or required scalars drop the frame, a
# non-finite OPTIONAL scalar is omitted so the skeleton still renders, and the survivor is always
# serialized with ``allow_nan=False``.

NUM_FINITE_KEYPOINTS: int = NUM_KEYPOINTS * COORD_DIM_2D
FINITE_INTERACTION_VALUE: float = 0.5


def _finite_keypoints() -> list[float]:
    """A clean, all-finite flat keypoint list of the 2D length the browser expects."""
    return [float(index) * 0.01 for index in range(NUM_FINITE_KEYPOINTS)]


def _emit_and_capture(
    worker: PoseWorker,
    message: object,
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """Drive ``_emit`` once and capture each JSON payload string handed to ``_broadcast``.

    ``_emit`` calls ``asyncio.run_coroutine_threadsafe(self._broadcast(payload), loop)``: the
    payload string is materialized when ``self._broadcast(payload)`` is *called*, so a recording
    ``_broadcast`` stub captures the exact string. ``run_coroutine_threadsafe`` is no-op'd both to
    avoid creating a real coroutine (no "never awaited" warning) and because the real one rejects a
    non-coroutine argument. ``worker._loop`` is a real, open event loop so the ``is_closed()`` gate
    passes honestly; nothing is ever scheduled on it.
    """
    import asyncio

    captured: list[str] = []

    def _record(payload: str) -> None:
        captured.append(payload)

    worker._broadcast = _record  # type: ignore[method-assign,assignment]
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", lambda *args, **kwargs: None)

    loop = asyncio.new_event_loop()
    worker._loop = loop
    try:
        worker._emit(message)  # type: ignore[arg-type]
    finally:
        loop.close()
    return captured


def test_emit_finite_message_broadcasts_valid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fully finite message → exactly one broadcast whose payload round-trips and carries fields.

    The happy path must serialize the four required keys plus any finite OPTIONAL fields, with no
    bare ``NaN`` / ``Infinity`` tokens that would break the browser's strict ``JSON.parse``.
    """
    import json

    worker = _make_worker(temporal=False)
    message = build_keypoint_message(
        keypoints=_finite_keypoints(),
        handedness="Right",
        confidence=DECODE_CONFIDENCE,
        ts=DECODE_TIMESTAMP,
        interaction="drag",
        interaction_value=FINITE_INTERACTION_VALUE,
        crop_box=CROP_BOX,
    )

    captured = _emit_and_capture(worker, message, monkeypatch)

    assert len(captured) == 1, "a finite message must produce exactly one broadcast"
    payload = captured[0]
    assert "NaN" not in payload and "Infinity" not in payload
    decoded = json.loads(payload)  # must not raise
    assert decoded["keypoints"] == _finite_keypoints()
    assert decoded["handedness"] == "Right"
    assert decoded["confidence"] == DECODE_CONFIDENCE
    assert decoded["ts"] == DECODE_TIMESTAMP
    assert decoded["interaction"] == "drag"
    assert decoded["interaction_value"] == FINITE_INTERACTION_VALUE
    assert decoded["crop_left"] == CROP_LEFT


def test_emit_nonfinite_optional_field_is_omitted_but_frame_broadcasts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-finite OPTIONAL scalar is dropped from the payload; the (renderable) frame still sends.

    A degenerate ``interaction_value`` (e.g. NaN from a divide-by-zero) must not poison the whole
    frame — the skeleton stays drawable, so only that one key is omitted and the rest broadcasts.
    """
    import json

    worker = _make_worker(temporal=False)
    message = build_keypoint_message(
        keypoints=_finite_keypoints(),
        handedness="Right",
        confidence=DECODE_CONFIDENCE,
        ts=DECODE_TIMESTAMP,
        interaction="drag",
        interaction_value=float("nan"),
    )

    captured = _emit_and_capture(worker, message, monkeypatch)

    assert len(captured) == 1, "a renderable frame must still broadcast once"
    payload = captured[0]
    assert "NaN" not in payload and "Infinity" not in payload
    decoded = json.loads(payload)  # must not raise
    assert "interaction_value" not in decoded, "the non-finite optional field must be omitted"
    # The rest of the frame survives intact.
    assert decoded["keypoints"] == _finite_keypoints()
    assert decoded["interaction"] == "drag"


def test_emit_nonfinite_keypoints_drops_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """A NaN anywhere in ``keypoints`` makes the hand un-drawable, so the frame is dropped."""
    worker = _make_worker(temporal=False)
    keypoints = _finite_keypoints()
    keypoints[0] = float("nan")
    message = build_keypoint_message(
        keypoints=keypoints,
        handedness="Right",
        confidence=DECODE_CONFIDENCE,
        ts=DECODE_TIMESTAMP,
    )

    captured = _emit_and_capture(worker, message, monkeypatch)

    assert captured == [], "non-finite keypoints must drop the frame (no broadcast)"


def test_emit_nonfinite_required_confidence_drops_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-finite REQUIRED scalar (``confidence``) drops the frame — no broadcast at all."""
    worker = _make_worker(temporal=False)
    message = build_keypoint_message(
        keypoints=_finite_keypoints(),
        handedness="Right",
        confidence=float("nan"),
        ts=DECODE_TIMESTAMP,
    )

    captured = _emit_and_capture(worker, message, monkeypatch)

    assert captured == [], "non-finite required confidence must drop the frame (no broadcast)"
