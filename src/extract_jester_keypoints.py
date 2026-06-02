"""Extract per-clip hand-keypoint sequences from the Jester dataset for dynamic-gesture training.

For each Jester clip (a folder of ordered JPEG frames) this runs the MediaPipe ``HandLandmarker``
on every frame, takes the first detected hand's 21 normalized landmarks as a ``[21, 2]`` vector, and
stacks them into a ``[T, 42]`` trajectory saved as a ``.npy`` file. It also writes a
``manifest.json`` of ``{npy_path, jester_label}`` entries consumed by
:class:`src.data.dynamic_gesture_dataset.JesterKeypointDataset`.

This runs AFTER the user downloads Jester. MediaPipe / OpenCV / the Jester directory are imported
lazily so the module imports cleanly (for tests and tooling) even when none are present. The
MediaPipe detector is built via :func:`src.localize.hand_localizer.build_image_landmarker` so the
detector configuration matches the live localizer.

CLI::

    python3 -m src.extract_jester_keypoints --jester-root data/jester \\
        --out-dir data/jester_keypoints
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # only for static typing — never imported at runtime
    import numpy.typing as npt

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers / strings in the body)                                       #
# --------------------------------------------------------------------------------------------- #
DEFAULT_JESTER_ROOT: str = "data/jester"
DEFAULT_OUT_DIR: str = "data/jester_keypoints"
DEFAULT_LANDMARKER_MODEL_PATH: str = "models/hand_landmarker.task"

MANIFEST_FILENAME: str = "manifest.json"
MANIFEST_KEY_NPY_PATH: str = "npy_path"
MANIFEST_KEY_LABEL: str = "jester_label"

# Jester ships a labels CSV (clip_id;label) and frame folders under <root>/<clip_id>/<frame>.jpg.
_LABELS_FILENAME_CANDIDATES: tuple[str, ...] = (
    "jester-v1-train.csv",
    "Train.csv",
    "labels.csv",
)
_LABEL_DELIMITER: str = ";"
_FRAME_GLOB: str = "*.jpg"
_NPY_SUFFIX: str = ".npy"


def _find_labels_file(jester_root: Path) -> Path:
    """Locate the Jester train-labels CSV under ``jester_root`` (first matching candidate)."""
    for candidate in _LABELS_FILENAME_CANDIDATES:
        path = jester_root / candidate
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"no Jester labels CSV found under {jester_root} "
        f"(looked for {', '.join(_LABELS_FILENAME_CANDIDATES)})"
    )


def _read_clip_labels(labels_file: Path) -> list[tuple[str, str]]:
    """Parse the ``clip_id<delim>label`` CSV into ``(clip_id, jester_label)`` pairs."""
    pairs: list[tuple[str, str]] = []
    for line in labels_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        clip_id, _, label = line.partition(_LABEL_DELIMITER)
        pairs.append((clip_id.strip(), label.strip()))
    return pairs


def _filter_clip_labels(
    clip_labels: list[tuple[str, str]],
    *,
    only_mapped: bool,
    per_class_cap: int | None,
) -> list[tuple[str, str]]:
    """Optionally drop unmapped Jester labels and cap clips per label, preserving input order.

    ``only_mapped`` keeps only clips whose Jester label is a key in ``JESTER_TO_DYNAMIC`` (the 10
    gesture labels plus the two explicit ``idle`` labels) — every other label otherwise collapses to
    ``idle`` and bloats that class. ``per_class_cap`` keeps at most that many clips per Jester label
    (first-encountered wins, so the result is deterministic). Both are no-ops at their defaults.
    """
    filtered = clip_labels
    if only_mapped:
        # Lazy import: keeps this module torch-free at import time (it lives in a torch module).
        from src.data.dynamic_gesture_dataset import JESTER_TO_DYNAMIC

        filtered = [(clip_id, label) for clip_id, label in filtered if label in JESTER_TO_DYNAMIC]
    if per_class_cap is not None and per_class_cap > 0:
        kept_per_label: dict[str, int] = {}
        capped: list[tuple[str, str]] = []
        for clip_id, label in filtered:
            if kept_per_label.get(label, 0) >= per_class_cap:
                continue
            kept_per_label[label] = kept_per_label.get(label, 0) + 1
            capped.append((clip_id, label))
        filtered = capped
    return filtered


def _frame_to_keypoints(
    frame_bgr: npt.NDArray[np.uint8],
    landmarker: object,
) -> npt.NDArray[np.float32] | None:
    """Run the landmarker on one BGR frame; return the first hand's ``[42]`` vector or ``None``.

    Imports MediaPipe / OpenCV lazily so this module stays importable without them.
    """
    import cv2  # type: ignore[import-untyped]
    import mediapipe as mp

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe expects RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    detection = landmarker.detect(mp_image)  # type: ignore[attr-defined]
    hand_landmarks = getattr(detection, "hand_landmarks", None)
    if not hand_landmarks:
        return None
    first_hand = hand_landmarks[0]  # take the first detected hand
    coords = np.asarray(
        [[landmark.x, landmark.y] for landmark in first_hand], dtype=np.float32
    )  # [21, 2] normalized
    return coords.reshape(-1)  # [42]


def _extract_clip(
    clip_dir: Path,
    landmarker: object,
) -> npt.NDArray[np.float32] | None:
    """Extract a ``[T, 42]`` keypoint trajectory from one Jester clip folder, or ``None`` if empty.

    Frames where no hand is detected reuse the previous frame's keypoints (edge-hold) so the time
    axis stays continuous; a clip with no detections at all returns ``None`` and is skipped.
    """
    import cv2  # type: ignore[import-untyped]

    frame_paths = sorted(clip_dir.glob(_FRAME_GLOB))
    trajectory: list[npt.NDArray[np.float32]] = []
    last_keypoints: npt.NDArray[np.float32] | None = None
    for frame_path in frame_paths:
        frame_bgr = cv2.imread(str(frame_path))
        if frame_bgr is None:
            continue
        keypoints = _frame_to_keypoints(frame_bgr, landmarker)
        if keypoints is None:
            keypoints = last_keypoints
        if keypoints is None:
            continue  # no hand seen yet; skip until the first detection
        last_keypoints = keypoints
        trajectory.append(keypoints)
    if not trajectory:
        return None
    return np.stack(trajectory, axis=0)  # [T, 42]


def extract_all(
    jester_root: str,
    out_dir: str,
    model_path: str = DEFAULT_LANDMARKER_MODEL_PATH,
    *,
    only_mapped: bool = False,
    per_class_cap: int | None = None,
) -> Path:
    """Extract keypoints for every labeled Jester clip and write a manifest; return its path.

    Builds the MediaPipe landmarker via the shared localizer helper, iterates the labeled clips,
    saves each clip's ``[T, 42]`` trajectory as ``<clip_id>.npy`` under ``out_dir``, and writes
    ``manifest.json``. Clips with no detected hand are skipped. ``only_mapped`` / ``per_class_cap``
    pre-filter the clip list (see :func:`_filter_clip_labels`) so a full ~148k-clip run can be
    narrowed to just the mapped gesture clips and balanced per label.
    """
    from src.localize.hand_localizer import build_image_landmarker  # lazy: pulls in mediapipe

    root = Path(jester_root)
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)

    labels_file = _find_labels_file(root)
    clip_labels = _read_clip_labels(labels_file)
    clip_labels = _filter_clip_labels(
        clip_labels, only_mapped=only_mapped, per_class_cap=per_class_cap
    )
    logger.info("extracting keypoints for %d Jester clips -> %s", len(clip_labels), destination)

    landmarker = build_image_landmarker(model_path)
    manifest: list[dict[str, str]] = []
    for clip_id, jester_label in clip_labels:
        clip_dir = root / clip_id
        if not clip_dir.is_dir():
            logger.warning("clip folder missing, skipping: %s", clip_dir)
            continue
        trajectory = _extract_clip(clip_dir, landmarker)
        if trajectory is None:
            logger.warning("no hand detected in clip %s; skipping", clip_id)
            continue
        npy_name = f"{clip_id}{_NPY_SUFFIX}"
        np.save(destination / npy_name, trajectory)
        manifest.append({MANIFEST_KEY_NPY_PATH: npy_name, MANIFEST_KEY_LABEL: jester_label})

    manifest_path = destination / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("wrote %d clips + manifest -> %s", len(manifest), manifest_path)
    return manifest_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Jester keypoint-extraction CLI."""
    parser = argparse.ArgumentParser(
        description="Extract per-clip hand keypoints from the Jester dataset."
    )
    parser.add_argument("--jester-root", type=str, default=DEFAULT_JESTER_ROOT)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-path", type=str, default=DEFAULT_LANDMARKER_MODEL_PATH)
    parser.add_argument(
        "--only-mapped",
        action="store_true",
        help="only extract clips whose Jester label maps to a dynamic gesture (drop the rest)",
    )
    parser.add_argument(
        "--per-class-cap",
        type=int,
        default=None,
        help="keep at most this many clips per Jester label (balances classes at the source)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Extract Jester keypoints to ``--out-dir`` and write the manifest. Returns an exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)
    extract_all(
        args.jester_root,
        args.out_dir,
        args.model_path,
        only_mapped=args.only_mapped,
        per_class_cap=args.per_class_cap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
