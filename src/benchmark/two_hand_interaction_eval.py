"""Two-hand interaction bake-off: the LEARNED ONNX vs the GEOMETRIC controller.

This harness answers one decision: on a held-out *participant* split of the extracted two-hand
clips, does the learned two-hand model beat the deterministic :class:`TwoHandInteractionController`
baseline? Both predictors are scored on the **same** windows so the comparison is apples-to-apples,
and the result (per-class accuracy + confusion + macro-F1 for each, plus a ``winner``) is written to
JSON.

Window construction mirrors what a ``TwoHandKeypointDataset`` would build from the extracted-clip
JSONL: group records by ``sequence_id``, sort by ``frame_index``, slide a length-``seq_len`` window
(stride 1), and label each window by its **last** frame's ``two_hand_label``. Last-frame is the
honest shared target because both predictors are causal — the learned GRU emits a last-timestep
class, and the controller's ``detect()`` reads the trailing window.

Per window:

* **Learned** — build ``[1, T, 84]`` where each frame is ``[left 21*(x,y) || right 21*(x,y)]``
  divided by the frame diagonal (``hypot(W, H)``); an absent hand contributes its 42 zeros. Run the
  ONNX session and ``argmax`` the ``[1, 6]`` logits. This is byte-for-byte the dataset's feature
  convention.
* **Geometric** — ``reset()`` the controller, feed every frame's ``(pinch_point, is_pinching)`` per
  hand (pinch point = thumb-tip/index-tip midpoint in full-frame px; pinching == present-and-finite;
  an absent hand is ``None``), then ``detect()`` once. The emitted verb string is already a member
  of :data:`TWO_HAND_INTERACTION_CLASSES`, so it maps back by ``.index()`` (its ``"none"`` -> id 0).

The ONNX session is pinned to ``CPUExecutionProvider``: evaluation does not need the GPU and CPU
dodges the WSL libcudart shadowing that can break GPU provider init outside the live supervisor.

Run directly::

    python3 -m src.benchmark.two_hand_interaction_eval \
        --onnx checkpoints/dynamic_gru_two_hand/model.onnx

This module is numpy + onnxruntime only (no torch) and reads the JSONL directly so it stays
importable even before ``TwoHandKeypointDataset`` exists.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.contracts import (
    KEYPOINT_NAMES,
    NUM_KEYPOINTS,
    NUM_TWO_HAND_INTERACTION_CLASSES,
    ONNX_INPUT_NAME_TWO_HAND,
    ONNX_OUTPUT_NAME_TWO_HAND,
    TWO_HAND_FEATURE_DIM,
    TWO_HAND_INTERACTION_CLASSES,
)
from src.interaction.pinch_detector import TwoHandInteractionController

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2  # keypoints are (x, y)
SINGLE_HAND_FEATURE_DIM: int = NUM_KEYPOINTS * COORD_DIM_2D  # 42 = one hand's flattened coords
DEFAULT_SEQ_LEN: int = 16  # window length, matches the two-hand dataset / dynamic seq_len
DEFAULT_VAL_FRACTION: float = 0.2  # fraction of participants held out for the "val" split
DEFAULT_KEYPOINTS_JSONL: str = "data/hot3d_two_hand_keypoints.jsonl"
DEFAULT_OUT_PATH: str = "logs/two_hand_bakeoff.json"
NONE_CLASS_ID: int = 0  # index of the "none" class in TWO_HAND_INTERACTION_CLASSES
CPU_PROVIDER: str = "CPUExecutionProvider"
SPLIT_TRAIN: str = "train"
SPLIT_VAL: str = "val"

THUMB_TIP_INDEX: int = KEYPOINT_NAMES.index("THUMB_TIP")
INDEX_FINGER_TIP_INDEX: int = KEYPOINT_NAMES.index("INDEX_FINGER_TIP")

# A window's batch/seq leading dims for the learned model input.
ONNX_BATCH_DIM: int = 1


# --------------------------------------------------------------------------------------------- #
# Pure metric helper (hermetic — no data, no model)                                              #
# --------------------------------------------------------------------------------------------- #
def confusion_and_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class accuracy, and the confusion matrix.

    Args:
        y_true: ground-truth class ids, each in ``[0, num_classes)``.
        y_pred: predicted class ids aligned with ``y_true``.
        num_classes: size of the full label space; metrics are averaged over ALL classes (so a
            class with no support still contributes ``0.0`` to macro-F1, never silently dropped).

    Returns:
        A JSON-serialisable dict with keys ``accuracy`` (float), ``macro_f1`` (float),
        ``per_class_accuracy`` (list[float] of length ``num_classes`` = recall per class), and
        ``confusion`` (nested ``num_classes x num_classes`` int lists, rows=true, cols=pred).

    Raises:
        ValueError: if the inputs disagree in length, ``num_classes`` is not positive, or any label
            falls outside ``[0, num_classes)``.
    """
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true / y_pred length mismatch: {len(y_true)} != {len(y_pred)}"
        )

    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for true_id, pred_id in zip(y_true, y_pred, strict=True):
        if not (0 <= int(true_id) < num_classes):
            raise ValueError(f"true label {true_id} out of range [0, {num_classes})")
        if not (0 <= int(pred_id) < num_classes):
            raise ValueError(f"pred label {pred_id} out of range [0, {num_classes})")
        confusion[int(true_id)][int(pred_id)] += 1

    total = len(y_true)
    correct = sum(confusion[k][k] for k in range(num_classes))
    accuracy = (correct / total) if total > 0 else 0.0

    per_class_accuracy: list[float] = []
    f1_scores: list[float] = []
    for cls in range(num_classes):
        true_positive = confusion[cls][cls]
        support = sum(confusion[cls])  # all true==cls
        predicted = sum(confusion[row][cls] for row in range(num_classes))  # all pred==cls

        recall = (true_positive / support) if support > 0 else 0.0
        precision = (true_positive / predicted) if predicted > 0 else 0.0
        denom = precision + recall
        f1 = (2.0 * precision * recall / denom) if denom > 0.0 else 0.0

        per_class_accuracy.append(recall)
        f1_scores.append(f1)

    macro_f1 = (sum(f1_scores) / num_classes) if num_classes > 0 else 0.0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_accuracy": per_class_accuracy,
        "confusion": confusion,
    }


# --------------------------------------------------------------------------------------------- #
# JSONL loading + windowing (mirrors TwoHandKeypointDataset)                                     #
# --------------------------------------------------------------------------------------------- #
def _coerce_keypoints(raw: Any) -> np.ndarray | None:
    """Coerce a JSONL ``keypoints_frame_*`` value to ``[21, 2]`` float, or ``None`` if absent.

    A hand is "absent" when its entry is ``null`` (``None``) or fails to parse to the canonical
    shape; the caller treats absent hands as 42 zeros (learned) / a missing hand (geometric).
    """
    if raw is None:
        return None
    array = np.asarray(raw, dtype=np.float64)
    if array.shape != (NUM_KEYPOINTS, COORD_DIM_2D):
        return None
    if not np.all(np.isfinite(array)):
        return None
    return array


class _Window:
    """One evaluation window: stacked per-frame hands plus the (last-frame) label and frame size.

    Attributes:
        left: list of length ``seq_len`` of ``[21, 2]`` arrays or ``None`` (absent hand) per frame.
        right: same for the right hand.
        label_id: integer class id (the window's LAST frame ``two_hand_label`` -> class index).
        frame_size: ``(W, H)`` used for diagonal normalization and the controller.
    """

    __slots__ = ("frame_size", "label_id", "left", "right")

    def __init__(
        self,
        left: list[np.ndarray | None],
        right: list[np.ndarray | None],
        label_id: int,
        frame_size: tuple[int, int],
    ) -> None:
        self.left = left
        self.right = right
        self.label_id = label_id
        self.frame_size = frame_size


def _label_to_id(label: Any) -> int:
    """Map a ``two_hand_label`` string to its class id; unknown / missing -> ``none`` (0)."""
    name = str(label) if label is not None else TWO_HAND_INTERACTION_CLASSES[NONE_CLASS_ID]
    if name in TWO_HAND_INTERACTION_CLASSES:
        return TWO_HAND_INTERACTION_CLASSES.index(name)
    return NONE_CLASS_ID


def _read_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    """Read every non-blank line of the extracted-clip JSONL into a list of record dicts."""
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{jsonl_path}: malformed JSON on line {line_number}: {error}"
                ) from error
    return records


def _select_split_participants(
    participants: set[str], split: str, val_fraction: float
) -> set[str]:
    """Return the participant ids belonging to ``split`` ("train" or "val").

    CRITICAL — this MUST match ``TwoHandKeypointDataset._select_participants`` byte-for-byte so the
    bake-off evaluates the learned model on the SAME held-out participants it did NOT train on
    (otherwise the learned numbers leak training participants and the acceptance bar is dishonest):
    sort the participant ids, hold out the FIRST ``round(val_fraction * n)`` as val, the rest train.
    """
    if split not in (SPLIT_TRAIN, SPLIT_VAL):
        raise ValueError(f"split must be '{SPLIT_TRAIN}' or '{SPLIT_VAL}', got {split!r}")

    ordered = sorted(participants)
    num_val = round(val_fraction * len(ordered))
    val_set = set(ordered[:num_val])
    train_set = set(ordered[num_val:])
    return val_set if split == SPLIT_VAL else train_set


def build_windows(
    records: Sequence[dict[str, Any]],
    seq_len: int,
    split: str,
    val_fraction: float,
) -> list[_Window]:
    """Build length-``seq_len`` sliding windows (stride 1) for the held-out ``split``.

    Records are grouped by ``sequence_id``, sorted by ``frame_index``, and every contiguous run of
    ``seq_len`` frames becomes one window labelled by its LAST frame's ``two_hand_label``. Only
    sequences whose participant falls in ``split`` are kept (participant-level split = no leakage).

    Args:
        records: parsed JSONL record dicts.
        seq_len: window length T.
        split: "train" or "val".
        val_fraction: fraction of participants held out for "val".

    Returns:
        A list of :class:`_Window`. Empty if no sequence in the split is long enough.

    Raises:
        ValueError: if ``seq_len < 1``.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    all_participants = {str(rec.get("participant_id", "")) for rec in records}
    kept = _select_split_participants(all_participants, split, val_fraction)

    by_sequence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if str(rec.get("participant_id", "")) in kept:
            by_sequence[str(rec.get("sequence_id", ""))].append(rec)

    windows: list[_Window] = []
    for sequence_id in sorted(by_sequence):
        frames = sorted(by_sequence[sequence_id], key=lambda r: int(r.get("frame_index", 0)))
        if len(frames) < seq_len:
            continue
        for start in range(len(frames) - seq_len + 1):
            clip = frames[start : start + seq_len]
            last = clip[-1]
            width, height = (int(last["frame_size"][0]), int(last["frame_size"][1]))
            left = [_coerce_keypoints(f.get("keypoints_frame_left")) for f in clip]
            right = [_coerce_keypoints(f.get("keypoints_frame_right")) for f in clip]
            windows.append(
                _Window(
                    left=left,
                    right=right,
                    label_id=_label_to_id(last.get("two_hand_label")),
                    frame_size=(width, height),
                )
            )
    return windows


# --------------------------------------------------------------------------------------------- #
# Predictors                                                                                     #
# --------------------------------------------------------------------------------------------- #
def _frame_diagonal(frame_size: tuple[int, int]) -> float:
    """Frame diagonal ``hypot(W, H)`` (>= 1) used to normalize learned-model coordinates."""
    return max(1.0, math.hypot(float(frame_size[0]), float(frame_size[1])))


def window_to_feature(window: _Window) -> np.ndarray:
    """Build the learned model's ``[1, T, 84]`` input for one window.

    Each frame is ``[left 21*(x,y) || right 21*(x,y)]`` in full-frame px divided by the frame
    diagonal; an absent hand contributes its 42 zeros. This matches the dataset's feature build.
    """
    seq_len = len(window.left)
    diagonal = _frame_diagonal(window.frame_size)
    feature = np.zeros((seq_len, TWO_HAND_FEATURE_DIM), dtype=np.float32)
    for frame_index in range(seq_len):
        left = window.left[frame_index]
        right = window.right[frame_index]
        if left is not None:
            feature[frame_index, :SINGLE_HAND_FEATURE_DIM] = (
                (left / diagonal).reshape(SINGLE_HAND_FEATURE_DIM).astype(np.float32)
            )
        if right is not None:
            feature[frame_index, SINGLE_HAND_FEATURE_DIM:] = (
                (right / diagonal).reshape(SINGLE_HAND_FEATURE_DIM).astype(np.float32)
            )
    return feature[np.newaxis, :, :]  # [1, T, 84]


def _pinch_point(keypoints: np.ndarray | None) -> tuple[tuple[float, float], bool] | None:
    """Derive a hand's ``(pinch_point_frame, is_pinching)`` from full-frame keypoints.

    Pinch point = thumb-tip / index-tip midpoint in full-frame px; a present-and-finite hand is
    treated as pinching (the simple gate the spec asks for). ``None`` when the hand is absent.
    """
    if keypoints is None:
        return None
    thumb = keypoints[THUMB_TIP_INDEX]
    index = keypoints[INDEX_FINGER_TIP_INDEX]
    midpoint = ((thumb[0] + index[0]) / 2.0, (thumb[1] + index[1]) / 2.0)
    return (float(midpoint[0]), float(midpoint[1])), True


def geometric_predict(
    window: _Window, controller: TwoHandInteractionController
) -> int:
    """Run the geometric baseline over one window and return its predicted class id.

    The controller is reset, fed every frame, then queried once. Its emitted verb string is a
    member of :data:`TWO_HAND_INTERACTION_CLASSES`, so it maps back by ``.index()``.
    """
    controller.reset()
    for frame_index in range(len(window.left)):
        controller.update(
            left=_pinch_point(window.left[frame_index]),
            right=_pinch_point(window.right[frame_index]),
            frame_size=window.frame_size,
        )
    name, _value = controller.detect()
    if name in TWO_HAND_INTERACTION_CLASSES:
        return TWO_HAND_INTERACTION_CLASSES.index(name)
    return NONE_CLASS_ID


def _build_onnx_session(onnx_path: Path) -> Any:
    """Build a CPU-only ONNX Runtime session for the learned two-hand model.

    Pinned to ``CPUExecutionProvider`` so eval does not depend on the GPU and dodges WSL libcudart
    shadowing. ``onnxruntime`` is imported lazily so this module imports without the runtime present
    (the hermetic metric test never touches a session).
    """
    import onnxruntime  # lazy import: keeps this module importable without ORT installed

    return onnxruntime.InferenceSession(str(onnx_path), providers=[CPU_PROVIDER])


def learned_predict(session: Any, window: _Window) -> int:
    """Run the learned ONNX model over one window and return its argmax class id."""
    feature = window_to_feature(window)
    outputs = session.run(
        [ONNX_OUTPUT_NAME_TWO_HAND], {ONNX_INPUT_NAME_TWO_HAND: feature}
    )
    logits = np.asarray(outputs[0]).reshape(-1)
    return int(np.argmax(logits))


# --------------------------------------------------------------------------------------------- #
# Top-level evaluation                                                                           #
# --------------------------------------------------------------------------------------------- #
def _decide_winner(learned_macro_f1: float, geometric_macro_f1: float) -> str:
    """Return "learned" | "geometric" | "tie" by comparing MACRO-F1.

    Raw accuracy is meaningless here: the data is ~98% ``none``, so an all-``none`` predictor scores
    ~0.98 while detecting nothing. Macro-F1 averages F1 over all classes (the ``none`` class and the
    five rare two-hand gestures count equally), so it actually reflects how well each predictor
    detects the GESTURES — which is the whole point of the bake-off.
    """
    if learned_macro_f1 > geometric_macro_f1:
        return "learned"
    if geometric_macro_f1 > learned_macro_f1:
        return "geometric"
    return "tie"


def evaluate_two_hand(
    jsonl_path: str | Path,
    onnx_path: str | Path,
    seq_len: int = DEFAULT_SEQ_LEN,
    split: str = SPLIT_VAL,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> dict[str, Any]:
    """Score the learned ONNX and the geometric controller on the SAME held-out windows.

    Args:
        jsonl_path: extracted two-hand clip JSONL (one record per line, schema in the module doc).
        onnx_path: the learned two-hand ONNX model (``[1, T, 84] -> [1, 6]``).
        seq_len: window length T (default 16).
        split: which participant split to score (default "val").
        val_fraction: fraction of participants held out for "val".

    Returns:
        ``{"classes", "learned", "geometric", "n_windows", "winner", "note"}`` where ``learned`` and
        ``geometric`` each hold ``{"accuracy","macro_f1","per_class_accuracy","confusion"}``.

    Raises:
        FileNotFoundError: if the JSONL or ONNX file is missing.
    """
    jsonl_path = Path(jsonl_path)
    onnx_path = Path(onnx_path)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"keypoints JSONL not found: {jsonl_path}")
    if not onnx_path.is_file():
        raise FileNotFoundError(f"two-hand ONNX model not found: {onnx_path}")

    records = _read_jsonl(jsonl_path)
    windows = build_windows(records, seq_len=seq_len, split=split, val_fraction=val_fraction)
    if not windows:
        logger.warning(
            "no '%s' windows built (seq_len=%d over %d records) — scores will be empty and "
            "'winner' meaningless; check that split sequences are at least seq_len frames long",
            split,
            seq_len,
            len(records),
        )

    session = _build_onnx_session(onnx_path)
    controller = TwoHandInteractionController()

    y_true: list[int] = []
    learned_pred: list[int] = []
    geometric_pred: list[int] = []
    for window in windows:
        y_true.append(window.label_id)
        learned_pred.append(learned_predict(session, window))
        geometric_pred.append(geometric_predict(window, controller))

    learned_metrics = confusion_and_metrics(
        y_true, learned_pred, NUM_TWO_HAND_INTERACTION_CLASSES
    )
    geometric_metrics = confusion_and_metrics(
        y_true, geometric_pred, NUM_TWO_HAND_INTERACTION_CLASSES
    )

    return {
        "classes": list(TWO_HAND_INTERACTION_CLASSES),
        "learned": learned_metrics,
        "geometric": geometric_metrics,
        "n_windows": len(windows),
        "winner": _decide_winner(
            float(learned_metrics["macro_f1"]), float(geometric_metrics["macro_f1"])
        ),
        "note": (
            "winner compares MACRO-F1 (not accuracy) on the held-out participant split — the data "
            "is ~98% 'none' so accuracy is dominated by the negative class. Caveat: two_hand_label "
            "is produced by the same rule-based controller, so the geometric baseline is "
            "upper-bounded by construction; treat it as a strong reference, not ground truth."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: run the two-hand bake-off and write the JSON report.

    Returns a process exit code: ``0`` on success, ``1`` if a required input is missing.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Bake-off: learned two-hand ONNX vs the geometric TwoHandInteractionController."
    )
    parser.add_argument("--keypoints-jsonl", default=DEFAULT_KEYPOINTS_JSONL)
    parser.add_argument("--onnx", required=True, help="path to the learned two-hand ONNX model")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--split", default=SPLIT_VAL, choices=(SPLIT_TRAIN, SPLIT_VAL))
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--out", default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    try:
        report = evaluate_two_hand(
            jsonl_path=args.keypoints_jsonl,
            onnx_path=args.onnx,
            seq_len=args.seq_len,
            split=args.split,
            val_fraction=args.val_fraction,
        )
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    logger.info(
        "two-hand bake-off | n_windows=%d | learned macroF1=%.4f (acc=%.4f) | "
        "geometric macroF1=%.4f (acc=%.4f) | winner=%s | -> %s",
        report["n_windows"],
        report["learned"]["macro_f1"],
        report["learned"]["accuracy"],
        report["geometric"]["macro_f1"],
        report["geometric"]["accuracy"],
        report["winner"],
        out_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
