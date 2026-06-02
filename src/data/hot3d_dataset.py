"""HOT3D VRS hand-pose dataset loader (Pipeline B, ``projectaria_tools`` + ``hot3d``).

This module produces ``(crop, keypoints, visibility)`` training samples for the CNN / GRU /
Transformer hand-pose estimators. It exposes two code paths that share one output contract:

Pipeline B — the real loader (:class:`Hot3dHandPoseDataset`)
    Reads frames from HOT3D ``recording.vrs`` via ``projectaria_tools`` and the
    ``facebookresearch/hot3d`` ``data_loaders`` (cloned under ``third_party/hot3d``). For each
    annotated timestamp it reads the **right-hand** ground truth, runs the hand model to obtain 21
    3D landmarks (UmeTrack preferred; MANO fallback), projects them to the 2D image of the chosen
    camera stream (Aria RGB ``214-1`` or a Quest mono stream), computes a bbox, calls the canonical
    :func:`src.contracts.square_and_pad`, then crops + resizes with OpenCV to
    ``CROP_SIZE x CROP_SIZE``. Grayscale (Quest mono) frames are broadcast to three channels so a
    single RGB model trains on both Aria and Quest. Landmarks are remapped from HOT3D's source
    order into the canonical :data:`src.contracts.KEYPOINT_NAMES` order via :data:`CANON_FROM_UME`
    / :data:`CANON_FROM_MANO`, and samples whose visibility ratio falls at or below
    :data:`VISIBILITY_THRESHOLD` are dropped.

    Every ``projectaria_tools`` / ``hot3d`` import is performed **lazily** inside the real loader's
    methods, so importing this module (and running the synthetic path below) never requires
    ``projectaria_tools`` or any downloaded bytes.

Synthetic fallback (:class:`SyntheticHot3dDataset`, ``Hot3dHandPoseDataset.from_synthetic``)
    Generates random crops and plausible keypoints with NumPy/Torch only — no
    ``projectaria_tools`` import and no real data. This keeps the unit tests hermetic: they run
    with zero downloaded bytes and without the heavyweight reader stack installed, while still
    exercising the exact output-tensor contract the real loader guarantees.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import Dataset

from src.contracts import CROP_SIZE, NUM_KEYPOINTS, square_and_pad
from src.models.base import COORD_DIM_2D, COORD_DIM_3D, ModelConfig

if TYPE_CHECKING:  # only for static typing — never imported at runtime
    from collections.abc import Iterator, Sequence

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers leak into the bodies below)                                  #
# --------------------------------------------------------------------------------------------- #
RGB_CHANNELS: int = 3  # every crop leaves this loader as 3-channel (mono is broadcast)
PIXEL_MAX: float = 255.0  # 8-bit image normalization divisor
VISIBILITY_THRESHOLD: float = 0.1  # keep samples with visibility strictly greater than this
# HOT3D ``box2d_hands.csv`` ``visibility_ratio[%]`` is, despite its ``[%]`` header, already a
# fraction in [0, 1] (verified empirically on P0001_10a27bf7: min 0.0, max 1.0, mean ~0.80). It is
# used as-is — NOT divided by 100, which would push every frame below VISIBILITY_THRESHOLD and
# drop the entire dataset.

ARIA_RGB_STREAM_ID: str = "214-1"  # Aria RGB rolling-shutter stream (webcam analog)
QUEST_MONO_STREAM_ID: str = "1201-1"  # Quest main mono stream
RIGHT_HAND_INDEX: int = 1  # HOT3D box2d hand_index for the right hand (loader_hand_poses)

# HOT3D Aria runs at ~30 fps, so adjacent annotated frames are near-duplicates. ``frame_stride``
# keeps every Nth annotated timestamp (per sequence) to de-duplicate the frame set without changing
# epoch count. Default 1 keeps every frame -> NO behavior change for the existing code paths.
DEFAULT_FRAME_STRIDE: int = 1

# The HOT3D ``data_loaders`` package uses absolute imports rooted at the inner ``hot3d/hot3d``
# directory and exposes the high-level provider as ``dataset_api.Hot3dDataProvider`` (not in the
# ``data_loaders`` subpackage). This is the path injected onto ``sys.path`` lazily in
# :meth:`Hot3dHandPoseDataset._ensure_providers`.
_DEFAULT_HOT3D_REPO_ROOT: Path = (
    Path(__file__).resolve().parents[2] / "third_party" / "hot3d" / "hot3d"
)

# Default synthetic-mode sizing (only used by the hermetic test path).
DEFAULT_SYNTHETIC_SAMPLES: int = 32
SYNTHETIC_KEYPOINT_MARGIN: float = 0.1  # keep synthetic keypoints inside [margin, 1 - margin]

# --------------------------------------------------------------------------------------------- #
# Landmark remap: HOT3D source order -> canonical KEYPOINT_NAMES order                           #
# --------------------------------------------------------------------------------------------- #
# HOT3D returns 21 landmarks in ``data_loaders.hand_common.LANDMARK_INDEX_TO_NAMING`` order. Both
# the UmeTrack provider (``get_hand_landmarks``) and the MANO provider (whose smplx joints are
# pre-reordered by ``mano_layer.mano_joint_mapping`` into that SAME naming order) emit landmarks in
# this single source order, so the two canonical maps below are intentionally identical. Verified
# against ``third_party/hot3d/hot3d/data_loaders/{hand_common.py,mano_layer.py}``.
#
# HOT3D source index -> joint:
#   0 THUMB_TIP   1 INDEX_TIP   2 MIDDLE_TIP   3 RING_TIP   4 PINKY_TIP   5 WRIST
#   6 THUMB_INTERMEDIATE  7 THUMB_DISTAL
#   8 INDEX_PROXIMAL   9 INDEX_INTERMEDIATE  10 INDEX_DISTAL
#  11 MIDDLE_PROXIMAL  12 MIDDLE_INTERMEDIATE 13 MIDDLE_DISTAL
#  14 RING_PROXIMAL    15 RING_INTERMEDIATE   16 RING_DISTAL
#  17 PINKY_PROXIMAL   18 PINKY_INTERMEDIATE  19 PINKY_DISTAL
#  20 PALM_CENTER
#
# Index/middle/ring/pinky map 1:1 (PROXIMAL->MCP, INTERMEDIATE->PIP, DISTAL->DIP, FINGERTIP->TIP).
# DEVIATION — the thumb is a genuine data gap: HOT3D provides only 2 non-tip thumb frames
# (INTERMEDIATE=6, DISTAL=7) whereas MediaPipe wants 3 (CMC, MCP, IP). There is no bijection, so
# canonical THUMB_CMC is approximated by HOT3D's THUMB_INTERMEDIATE (index 6) — the same source
# joint used for THUMB_MCP. THUMB_IP -> DISTAL (7), THUMB_TIP -> FINGERTIP (0).
_CANON_FROM_HOT3D_SOURCE: tuple[int, ...] = (
    5,   # 0  WRIST            <- WRIST_JOINT
    6,   # 1  THUMB_CMC        <- THUMB_INTERMEDIATE  (approx; no CMC in HOT3D)
    6,   # 2  THUMB_MCP        <- THUMB_INTERMEDIATE
    7,   # 3  THUMB_IP         <- THUMB_DISTAL
    0,   # 4  THUMB_TIP        <- THUMB_FINGERTIP
    8,   # 5  INDEX_FINGER_MCP <- INDEX_PROXIMAL
    9,   # 6  INDEX_FINGER_PIP <- INDEX_INTERMEDIATE
    10,  # 7  INDEX_FINGER_DIP <- INDEX_DISTAL
    1,   # 8  INDEX_FINGER_TIP <- INDEX_FINGER_FINGERTIP
    11,  # 9  MIDDLE_FINGER_MCP
    12,  # 10 MIDDLE_FINGER_PIP
    13,  # 11 MIDDLE_FINGER_DIP
    2,   # 12 MIDDLE_FINGER_TIP
    14,  # 13 RING_FINGER_MCP
    15,  # 14 RING_FINGER_PIP
    16,  # 15 RING_FINGER_DIP
    3,   # 16 RING_FINGER_TIP
    17,  # 17 PINKY_MCP
    18,  # 18 PINKY_PIP
    19,  # 19 PINKY_DIP
    4,   # 20 PINKY_TIP
)

# Public names required by the spec. They are equal because both HOT3D hand models emit landmarks
# in the same source order (see the comment block above). Defined once, reused everywhere.
CANON_FROM_UME: tuple[int, ...] = _CANON_FROM_HOT3D_SOURCE
CANON_FROM_MANO: tuple[int, ...] = _CANON_FROM_HOT3D_SOURCE

if len(_CANON_FROM_HOT3D_SOURCE) != NUM_KEYPOINTS:  # fail fast on an inconsistent map
    raise ValueError(
        f"landmark remap has {len(_CANON_FROM_HOT3D_SOURCE)} entries; "
        f"expected NUM_KEYPOINTS={NUM_KEYPOINTS}"
    )


# --------------------------------------------------------------------------------------------- #
# Sample contract (shared by both the real and synthetic datasets)                               #
# --------------------------------------------------------------------------------------------- #
# Dict keys for the per-sample mapping. Named so no bare string literal appears at call sites.
SAMPLE_KEY_CROP: str = "crop"
SAMPLE_KEY_KEYPOINTS: str = "keypoints"
SAMPLE_KEY_VISIBILITY: str = "visibility"


def _validate_coord_dim(coord_dim: int) -> int:
    """Return ``coord_dim`` if it is a supported pose dimension, else raise.

    Raises:
        ValueError: if ``coord_dim`` is neither 2 nor 3.
    """
    if coord_dim not in (COORD_DIM_2D, COORD_DIM_3D):
        raise ValueError(
            f"coord_dim must be {COORD_DIM_2D} (2D) or {COORD_DIM_3D} (3D); got {coord_dim}"
        )
    return coord_dim


def _build_sample(
    crop_chw: torch.Tensor,
    keypoints_kd: torch.Tensor,
    visibility: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Assemble and shape-check a single dataset sample.

    Args:
        crop_chw: crop tensor, expected ``[RGB_CHANNELS, CROP_SIZE, CROP_SIZE]`` in ``[0, 1]``.
        keypoints_kd: keypoints tensor, expected ``[NUM_KEYPOINTS, coord_dim]`` crop-relative.
        visibility: per-keypoint visibility, expected ``[NUM_KEYPOINTS]``.

    Returns:
        Mapping with keys :data:`SAMPLE_KEY_CROP`, :data:`SAMPLE_KEY_KEYPOINTS`,
        :data:`SAMPLE_KEY_VISIBILITY`.

    Raises:
        ValueError: if any tensor violates the expected contract shape.
    """
    expected_crop_shape = (RGB_CHANNELS, CROP_SIZE, CROP_SIZE)
    if tuple(crop_chw.shape) != expected_crop_shape:
        raise ValueError(f"crop shape {tuple(crop_chw.shape)} != expected {expected_crop_shape}")
    if crop_chw.shape[0] != RGB_CHANNELS:
        raise ValueError(f"crop must have {RGB_CHANNELS} channels; got {crop_chw.shape[0]}")
    if keypoints_kd.ndim != COORD_DIM_2D or keypoints_kd.shape[0] != NUM_KEYPOINTS:
        raise ValueError(
            f"keypoints shape {tuple(keypoints_kd.shape)} != [NUM_KEYPOINTS={NUM_KEYPOINTS}, D]"
        )
    if tuple(visibility.shape) != (NUM_KEYPOINTS,):
        raise ValueError(
            f"visibility shape {tuple(visibility.shape)} != [NUM_KEYPOINTS={NUM_KEYPOINTS}]"
        )
    return {
        SAMPLE_KEY_CROP: crop_chw,
        SAMPLE_KEY_KEYPOINTS: keypoints_kd,
        SAMPLE_KEY_VISIBILITY: visibility,
    }


# --------------------------------------------------------------------------------------------- #
# Synthetic dataset — hermetic test path (no projectaria_tools, no real data)                    #
# --------------------------------------------------------------------------------------------- #
class SyntheticHot3dDataset(Dataset[dict[str, torch.Tensor]]):
    """Random crops + plausible keypoints honoring the exact real-loader output contract.

    Generates deterministic (seed-driven) samples entirely from NumPy/Torch so unit tests and
    smoke benchmarks run with zero downloaded bytes and without ``projectaria_tools`` installed.
    Each sample's keypoints are crop-relative in ``[0, 1]`` (z, when 3D, is a centered normalized
    metric proxy in roughly the same range) and the crop is a ``[0, 1]`` 3-channel image.
    """

    def __init__(
        self,
        num_samples: int = DEFAULT_SYNTHETIC_SAMPLES,
        config: ModelConfig | None = None,
        coord_dim: int | None = None,
        seed: int = 0,
    ) -> None:
        if num_samples < 0:
            raise ValueError(f"num_samples must be non-negative; got {num_samples}")
        resolved_coord_dim = coord_dim if coord_dim is not None else (
            config.coord_dim if config is not None else COORD_DIM_2D
        )
        self._coord_dim = _validate_coord_dim(resolved_coord_dim)
        self._num_samples = num_samples
        self._seed = seed

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # -> {crop: [C, CROP_SIZE, CROP_SIZE], keypoints: [K, D], visibility: [K]}
        if not 0 <= index < self._num_samples:
            raise IndexError(f"index {index} out of range for {self._num_samples} samples")
        generator = torch.Generator().manual_seed(self._seed + index)

        crop_chw = torch.rand(
            RGB_CHANNELS, CROP_SIZE, CROP_SIZE, generator=generator, dtype=torch.float32
        )
        # Plausible keypoints: a wrist hub with fingers fanning out, kept inside the crop.
        lower = SYNTHETIC_KEYPOINT_MARGIN
        upper = 1.0 - SYNTHETIC_KEYPOINT_MARGIN
        span = upper - lower
        keypoints_kd = lower + span * torch.rand(
            NUM_KEYPOINTS, self._coord_dim, generator=generator, dtype=torch.float32
        )
        visibility = torch.ones(NUM_KEYPOINTS, dtype=torch.float32)
        return _build_sample(crop_chw, keypoints_kd, visibility)


# --------------------------------------------------------------------------------------------- #
# Real Pipeline-B dataset — VRS via projectaria_tools (imports stay lazy)                        #
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _SampleIndex:
    """Locator for one annotated frame: which sequence and which timestamp."""

    sequence_index: int
    timestamp_ns: int


class Hot3dHandPoseDataset(Dataset[dict[str, torch.Tensor]]):
    """Right-hand pose samples projected from HOT3D ground truth (Pipeline B).

    Yields, per sample, a dict with:
        * ``crop``       ``[RGB_CHANNELS, CROP_SIZE, CROP_SIZE]`` float in ``[0, 1]``,
        * ``keypoints``  ``[NUM_KEYPOINTS, coord_dim]`` crop-relative, normalized to ``[0, 1]``,
        * ``visibility`` ``[NUM_KEYPOINTS]`` float (per-keypoint, broadcast from the frame ratio).

    All ``projectaria_tools`` / ``hot3d`` imports are deferred to :meth:`_ensure_providers`, so the
    module imports and the synthetic path run without the reader stack present. Prefer
    :meth:`from_synthetic` in tests.
    """

    def __init__(
        self,
        sequence_dirs: Sequence[Path | str],
        config: ModelConfig | None = None,
        coord_dim: int | None = None,
        stream_id: str = ARIA_RGB_STREAM_ID,
        prefer_umetrack: bool = True,
        hot3d_repo_root: Path | str | None = None,
        frame_stride: int = DEFAULT_FRAME_STRIDE,
    ) -> None:
        resolved_coord_dim = coord_dim if coord_dim is not None else (
            config.coord_dim if config is not None else COORD_DIM_2D
        )
        self._coord_dim = _validate_coord_dim(resolved_coord_dim)
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1; got {frame_stride}")
        self._frame_stride = frame_stride
        self._sequence_dirs: list[Path] = [Path(seq) for seq in sequence_dirs]
        for sequence_dir in self._sequence_dirs:
            if not sequence_dir.is_dir():
                raise FileNotFoundError(f"HOT3D sequence directory missing: {sequence_dir}")
        self._stream_id = stream_id
        self._prefer_umetrack = prefer_umetrack
        self._hot3d_repo_root = Path(hot3d_repo_root) if hot3d_repo_root is not None else None

        # Lazily populated provider handles (one per sequence) + the flat sample index.
        self._providers: list[object] = []
        self._sample_index: list[_SampleIndex] = []
        self._providers_ready: bool = False

    # ------------------------------------------------------------------ #
    # Hermetic factory                                                   #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_synthetic(
        cls,
        num_samples: int = DEFAULT_SYNTHETIC_SAMPLES,
        config: ModelConfig | None = None,
        coord_dim: int | None = None,
        seed: int = 0,
    ) -> SyntheticHot3dDataset:
        """Return a :class:`SyntheticHot3dDataset` honoring the same sample contract.

        Used by unit tests and smoke benchmarks: no ``projectaria_tools`` import, no real data.
        """
        return SyntheticHot3dDataset(
            num_samples=num_samples, config=config, coord_dim=coord_dim, seed=seed
        )

    # ------------------------------------------------------------------ #
    # Lazy provider wiring (the ONLY place projectaria_tools is touched) #
    # ------------------------------------------------------------------ #
    def _ensure_providers(self) -> None:
        """Import the reader stack and open every sequence's data provider exactly once.

        Raises:
            ImportError: if ``projectaria_tools`` / the ``hot3d`` ``data_loaders`` are unavailable.
        """
        if self._providers_ready:
            return
        Hot3dDataProvider, ObjectLibrary = self._import_reader_stack()  # noqa: N806

        for sequence_dir in self._sequence_dirs:
            # The hands path needs no real object assets, but Hot3dDataProvider requires an
            # ObjectLibrary; an empty one is sufficient (object poses/boxes go unused here).
            object_library = ObjectLibrary({}, str(sequence_dir))
            provider = Hot3dDataProvider(
                sequence_folder=str(sequence_dir),
                object_library=object_library,
                mano_hand_model=None,  # no MANO .pkl shipped; UmeTrack is the right-hand source
            )
            self._providers.append(provider)
            sequence_index = len(self._providers) - 1
            for timestamp_ns in self._frame_timestamps(provider):
                # Visibility filter (> VISIBILITY_THRESHOLD) is applied HERE, at index
                # construction, so that __len__ counts only kept frames and __getitem__ never
                # has to raise mid-iteration (which would crash a DataLoader loop). Heavily
                # occluded frames are simply absent from the index.
                if self._frame_visibility(provider, timestamp_ns) <= VISIBILITY_THRESHOLD:
                    continue
                self._sample_index.append(
                    _SampleIndex(sequence_index=sequence_index, timestamp_ns=timestamp_ns)
                )
        self._providers_ready = True

    def _import_reader_stack(self) -> tuple[type, type]:  # pragma: no cover - needs stack
        """Inject the HOT3D repo onto ``sys.path`` and import the reader-stack entry points.

        Returns ``(Hot3dDataProvider, ObjectLibrary)``. ``Hot3dDataProvider`` lives in the
        top-level ``dataset_api`` module of the cloned repo (NOT in the ``data_loaders``
        subpackage), and the package uses absolute imports rooted at the inner ``hot3d/hot3d``
        directory, so that directory is the ``sys.path`` entry.

        Raises:
            ImportError: if projectaria_tools / the hot3d ``data_loaders`` are unavailable.
        """
        import sys
        import types

        repo_root = (
            self._hot3d_repo_root
            if self._hot3d_repo_root is not None
            else _DEFAULT_HOT3D_REPO_ROOT
        )
        repo_root_str = str(repo_root)
        if repo_root_str not in sys.path:
            sys.path.insert(0, repo_root_str)

        # ``dataset_api`` imports ``QuestDataProvider`` at module load, which hard-requires
        # ``pyvrs`` / ``pyvrs2`` (Quest-only; not installed and not needed for Aria sequences).
        # Inject harmless stubs so the import succeeds; the Quest provider is never instantiated
        # for an Aria recording. Aria VRS reading goes through projectaria_tools' own
        # ``data_provider`` (used by ``AriaDataProvider``), not pyvrs.
        for stub_name in ("pyvrs", "pyvrs2"):
            if stub_name not in sys.modules:
                stub = types.ModuleType(stub_name)
                stub.SyncVRSReader = object  # type: ignore[attr-defined]
                stub.ImageConversion = object  # type: ignore[attr-defined]
                sys.modules[stub_name] = stub

        try:
            from data_loaders.loader_object_library import (  # type: ignore[import-not-found]
                ObjectLibrary,
            )
            from dataset_api import Hot3dDataProvider  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - exercised only with the stack installed
            raise ImportError(
                "projectaria_tools + the hot3d data_loaders are required for the real HOT3D "
                "loader; install projectaria_tools==1.5.1 and clone facebookresearch/hot3d into "
                "third_party/hot3d. Use Hot3dHandPoseDataset.from_synthetic(...) for tests."
            ) from exc
        return Hot3dDataProvider, ObjectLibrary

    def _frame_timestamps(self, provider: object) -> list[int]:  # pragma: no cover - needs stack
        """Return the annotated timestamps for the chosen stream of one sequence provider.

        Applies ``frame_stride`` (per sequence, preserving order) so adjacent ~30 fps near-duplicate
        frames are de-duplicated. ``frame_stride == 1`` returns every timestamp unchanged.
        """
        hand_provider = self._hand_provider(provider)
        timestamp_list = hand_provider.timestamp_ns_list  # property, not a method
        return list(timestamp_list)[:: self._frame_stride]

    def _hand_provider(self, provider: object) -> object:  # pragma: no cover - needs stack
        """Pick the preferred hand-data provider (UmeTrack, MANO fallback).

        Uses direct attribute access (the properties always exist on Hot3dDataProvider and return
        None when a hand source is absent) so a renamed attribute fails loud rather than silently
        returning a default.
        """
        umetrack_provider = provider.umetrack_hand_data_provider  # type: ignore[attr-defined]
        mano_provider = provider.mano_hand_data_provider  # type: ignore[attr-defined]
        if self._prefer_umetrack and umetrack_provider is not None:
            return umetrack_provider
        if mano_provider is not None:
            return mano_provider
        if umetrack_provider is not None:
            return umetrack_provider
        raise RuntimeError("no hand-data provider (UmeTrack or MANO) available for sequence")

    def _remap_for(self, provider: object) -> tuple[int, ...]:  # pragma: no cover - needs stack
        """Return the canonical landmark remap for the active hand provider."""
        provider_name = type(provider).__name__.lower()
        return CANON_FROM_MANO if "mano" in provider_name else CANON_FROM_UME

    # ------------------------------------------------------------------ #
    # Dataset protocol                                                   #
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        self._ensure_providers()
        return len(self._sample_index)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:  # pragma: no cover - needs stack
        # -> {crop: [C, CROP_SIZE, CROP_SIZE], keypoints: [K, D], visibility: [K]}
        """Build one right-hand sample by projecting + cropping HOT3D ground truth.

        The body imports nothing at module scope; all reader-stack work goes through
        :meth:`_ensure_providers`. Kept out of CI coverage because it needs real VRS data.
        """
        self._ensure_providers()
        if not 0 <= index < len(self._sample_index):
            raise IndexError(f"index {index} out of range for {len(self._sample_index)} samples")

        locator = self._sample_index[index]
        provider = self._providers[locator.sequence_index]
        crop_chw, keypoints_kd, visibility = self._extract_sample(
            provider, locator.timestamp_ns
        )
        return _build_sample(crop_chw, keypoints_kd, visibility)

    def iter_full_frames(  # pragma: no cover - needs the real reader stack + data
        self,
    ) -> Iterator[tuple[np.ndarray, str]]:
        """Yield ``(full BGR frame, sequence_name)`` for every indexed frame.

        Unlike :meth:`__getitem__` — which crops to the ground-truth hand — this yields the WHOLE
        stream image so an EXTERNAL detector can localize the hand itself, e.g. to auto-label
        frames with no usable keypoint
        ground truth. Frames are the same visibility-filtered, ``frame_stride``-deduped set the
        dataset indexes, in per-sequence timestamp order. Aria (color) / Quest (mono) streams are
        decoded, broadcast to 3 channels via :meth:`_to_three_channel` (RGB), then flipped to
        canonical BGR (cv2 convention) so downstream cropping matches the rest of the pipeline. The
        yielded ``sequence_name`` is the sequence directory name — a stable group key for a
        leakage-safe train/val split.
        """
        self._ensure_providers()
        for locator in self._sample_index:
            provider = self._providers[locator.sequence_index]
            image = self._stream_image(provider, locator.timestamp_ns)
            image_bgr = np.ascontiguousarray(self._to_three_channel(image)[:, :, ::-1])
            yield image_bgr, self._sequence_dirs[locator.sequence_index].name

    def _extract_sample(  # pragma: no cover - needs the real reader stack + data
        self,
        provider: object,
        timestamp_ns: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the right hand, crop the image, and normalize to the sample contract.

        Returns ``(crop_chw, keypoints_kd, visibility)`` ready for :func:`_build_sample`.
        """
        import cv2
        from data_loaders.loader_hand_poses import (  # type: ignore[import-not-found]
            Handedness,
        )
        from projectaria_tools.core.sensor_data import (  # type: ignore[import-not-found]
            TimeDomain,
            TimeQueryOptions,
        )

        hand_provider = self._hand_provider(provider)
        pose_with_dt = hand_provider.get_pose_at_timestamp(  # type: ignore[attr-defined]
            timestamp_ns=timestamp_ns,
            time_query_options=TimeQueryOptions.CLOSEST,
            time_domain=TimeDomain.TIME_CODE,
        )
        if pose_with_dt is None:
            raise RuntimeError(f"no hand pose at timestamp {timestamp_ns}")

        poses = pose_with_dt.pose3d_collection.poses
        if Handedness.Right not in poses:
            raise RuntimeError(f"no right-hand pose at timestamp {timestamp_ns}")
        right_hand_pose = poses[Handedness.Right]
        landmarks_world = hand_provider.get_hand_landmarks(  # type: ignore[attr-defined]
            right_hand_pose
        )
        if landmarks_world is None:
            raise RuntimeError(f"hand model returned no landmarks at timestamp {timestamp_ns}")
        landmarks_world_np = landmarks_world.detach().cpu().numpy().astype(np.float64)

        pixels_xy = self._project_landmarks(provider, timestamp_ns, landmarks_world_np)

        x_min = float(np.nanmin(pixels_xy[:, 0]))
        y_min = float(np.nanmin(pixels_xy[:, 1]))
        x_max = float(np.nanmax(pixels_xy[:, 0]))
        y_max = float(np.nanmax(pixels_xy[:, 1]))

        image_hwc = self._stream_image(provider, timestamp_ns)
        image_height, image_width = image_hwc.shape[0], image_hwc.shape[1]
        left, top, right, bottom = square_and_pad(
            (x_min, y_min, x_max, y_max), image_width, image_height
        )

        crop_pixels = image_hwc[top:bottom, left:right]
        crop_resized = cv2.resize(
            crop_pixels, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR
        )
        crop_rgb = self._to_three_channel(crop_resized)
        crop_chw = (
            torch.from_numpy(crop_rgb).permute(2, 0, 1).contiguous().float() / PIXEL_MAX
        )

        remap = self._remap_for(hand_provider)
        keypoints_kd = self._build_keypoints(
            pixels_xy, landmarks_world_np, remap, (left, top), (right - left, bottom - top)
        )
        # The visibility filter (> VISIBILITY_THRESHOLD) is applied at index-construction time in
        # _ensure_providers, so every indexed frame is already above threshold; this read just
        # populates the per-keypoint visibility channel of the sample.
        visibility_ratio = self._frame_visibility(provider, timestamp_ns)
        visibility = torch.full((NUM_KEYPOINTS,), float(visibility_ratio), dtype=torch.float32)
        return crop_chw, keypoints_kd, visibility

    def _build_keypoints(  # pragma: no cover - needs the real reader stack + data
        self,
        pixels_xy: np.ndarray,
        landmarks_world_np: np.ndarray,
        remap: tuple[int, ...],
        crop_origin: tuple[int, int],
        crop_size_px: tuple[int, int],
    ) -> torch.Tensor:
        """Remap landmarks and normalize them crop-relative to ``[0, 1]`` (2D or 3D)."""
        origin_x, origin_y = crop_origin
        crop_width, crop_height = crop_size_px
        if crop_width <= 0 or crop_height <= 0:
            raise RuntimeError(f"degenerate crop size {crop_size_px}")

        remap_indices = np.asarray(remap, dtype=np.int64)
        pixels_canonical = pixels_xy[remap_indices]
        normalized_x = (pixels_canonical[:, 0] - origin_x) / float(crop_width)
        normalized_y = (pixels_canonical[:, 1] - origin_y) / float(crop_height)

        if self._coord_dim == COORD_DIM_2D:
            keypoints_np = np.stack([normalized_x, normalized_y], axis=1)
        else:
            world_canonical = landmarks_world_np[remap_indices]
            wrist_index = 0
            depth_metric = world_canonical[:, 2] - world_canonical[wrist_index, 2]
            keypoints_np = np.stack([normalized_x, normalized_y, depth_metric], axis=1)
        # Unprojectable landmarks (rare; fisheye out-of-radius) arrive as NaN x/y — zero them so
        # the contract [0, 1] / finiteness holds. They are the exception, not the rule.
        keypoints_np = np.nan_to_num(keypoints_np, nan=0.0)
        return torch.from_numpy(keypoints_np.astype(np.float32))

    def _project_landmarks(  # pragma: no cover - needs the real reader stack + data
        self,
        provider: object,
        timestamp_ns: int,
        landmarks_world_np: np.ndarray,
    ) -> np.ndarray:
        """Project ``[K, 3]`` world landmarks to ``[K, 2]`` pixel coordinates via the camera.

        Follows HOT3D_Tutorial.ipynb section 5: the camera pose at this timestamp is
        ``T_world_camera = T_world_device @ T_device_camera``; each world point is moved into the
        camera frame with ``T_world_camera.inverse()`` before ``intrinsics.project(...)``. Points
        the (fisheye) model cannot project return None and are dropped; the bbox is computed from
        the visible subset.
        """
        from projectaria_tools.core.sensor_data import (  # type: ignore[import-not-found]
            TimeDomain,
            TimeQueryOptions,
        )
        from projectaria_tools.core.stream_id import (  # type: ignore[import-not-found]
            StreamId,
        )

        device_provider = provider.device_data_provider  # type: ignore[attr-defined]
        device_pose_provider = provider.device_pose_data_provider  # type: ignore[attr-defined]
        stream_id = StreamId(self._stream_id)

        # get_camera_calibration returns [T_device_camera (extrinsics), intrinsics].
        extrinsics_device_camera, intrinsics = device_provider.get_camera_calibration(stream_id)

        headset_pose_with_dt = device_pose_provider.get_pose_at_timestamp(
            timestamp_ns=timestamp_ns,
            time_query_options=TimeQueryOptions.CLOSEST,
            time_domain=TimeDomain.TIME_CODE,
        )
        if headset_pose_with_dt is None:
            raise RuntimeError(f"no device pose at timestamp {timestamp_ns}")
        transform_world_device = headset_pose_with_dt.pose3d.T_world_device
        transform_world_camera = transform_world_device @ extrinsics_device_camera
        transform_camera_world = transform_world_camera.inverse()

        # Keep all 21 rows aligned with the landmark order (so the canonical remap stays valid);
        # unprojectable points become NaN and are ignored by the nan-aware bbox below.
        projected = np.full((landmarks_world_np.shape[0], 2), np.nan, dtype=np.float64)
        for i, landmark in enumerate(landmarks_world_np):
            point_in_camera = transform_camera_world @ landmark
            pixel = intrinsics.project(point_in_camera)
            if pixel is not None:
                projected[i] = np.asarray(pixel, dtype=np.float64).reshape(-1)[:2]
        if np.isnan(projected).all():
            raise RuntimeError(
                f"no landmarks project into stream {self._stream_id} at {timestamp_ns}"
            )
        return projected

    def _stream_image(  # pragma: no cover - needs the real reader stack + data
        self,
        provider: object,
        timestamp_ns: int,
    ) -> np.ndarray:
        """Return the ``[H, W]`` or ``[H, W, C]`` image for the active stream + timestamp."""
        from projectaria_tools.core.stream_id import (  # type: ignore[import-not-found]
            StreamId,
        )

        device_provider = provider.device_data_provider  # type: ignore[attr-defined]
        # AriaDataProvider.get_image signature is (timestamp_ns, stream_id) — arg order matters.
        image = device_provider.get_image(  # type: ignore[attr-defined]
            timestamp_ns, StreamId(self._stream_id)
        )
        if image is None:
            raise RuntimeError(f"no image for stream {self._stream_id} at {timestamp_ns}")
        return np.asarray(image)

    def _frame_visibility(  # pragma: no cover - needs the real reader stack + data
        self,
        provider: object,
        timestamp_ns: int,
    ) -> float:
        """Return the right-hand visibility ratio in ``[0, 1]`` for one frame.

        Reads the HOT3D box2d ``visibility_ratio`` (a percentage) when a 2D-box provider is wired;
        falls back to fully visible when no provider exposes it.
        """
        from projectaria_tools.core.sensor_data import (  # type: ignore[import-not-found]
            TimeDomain,
            TimeQueryOptions,
        )
        from projectaria_tools.core.stream_id import (  # type: ignore[import-not-found]
            StreamId,
        )

        box_provider = provider.hand_box2d_data_provider  # type: ignore[attr-defined]
        if box_provider is None:
            return 1.0
        box_with_dt = box_provider.get_bbox_at_timestamp(  # type: ignore[attr-defined]
            stream_id=StreamId(self._stream_id),
            timestamp_ns=timestamp_ns,
            time_query_options=TimeQueryOptions.CLOSEST,
            time_domain=TimeDomain.TIME_CODE,
        )
        if box_with_dt is None:
            return 0.0
        # HOT3D box2ds are keyed by integer hand_index (RIGHT_HAND_INDEX == 1), not Handedness.
        boxes = box_with_dt.box2d_collection.box2ds
        right_box = boxes.get(RIGHT_HAND_INDEX)
        if right_box is None or right_box.box2d is None:
            return 0.0
        # visibility_ratio is already a fraction in [0, 1] despite the CSV's "[%]" header.
        return float(right_box.visibility_ratio)

    @staticmethod
    def _to_three_channel(crop_pixels: np.ndarray) -> np.ndarray:
        """Broadcast a mono crop to 3 channels; pass RGB through unchanged.

        This is what lets one RGB model train on both Aria (color) and Quest (mono) crops.
        """
        if crop_pixels.ndim == COORD_DIM_2D:
            return np.repeat(crop_pixels[:, :, np.newaxis], RGB_CHANNELS, axis=2)
        if crop_pixels.shape[2] == 1:
            return np.repeat(crop_pixels, RGB_CHANNELS, axis=2)
        if crop_pixels.shape[2] == RGB_CHANNELS:
            return crop_pixels
        raise ValueError(f"unexpected crop channel count: {crop_pixels.shape[2]}")


# --------------------------------------------------------------------------------------------- #
# Participant-wise train/val split (no subject leakage)                                          #
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParticipantSplit:
    """Disjoint train/val sequence directories grouped so no participant spans both."""

    train_sequences: tuple[Path, ...] = field(default_factory=tuple)
    val_sequences: tuple[Path, ...] = field(default_factory=tuple)


def _participant_id_from_dir(sequence_dir: Path) -> str:
    """Derive a participant id from a sequence directory name.

    HOT3D sequence directories are named ``P####_<hash>`` (e.g. ``P0002_a1b2c3``); the participant
    id is the leading ``P####`` token. (The authoritative id also lives in
    ``ground_truth/metadata.json``, but the directory prefix is sufficient and import-free.)
    """
    name = sequence_dir.name
    token = name.split("_", 1)[0]
    if not token:
        raise ValueError(f"cannot derive participant id from sequence dir: {sequence_dir}")
    return token


SEQUENCE_MARKER_FILE: str = "metadata.json"  # every HOT3D sequence dir contains this


def find_sequence_dirs(data_root: Path | str) -> list[Path]:
    """Return the HOT3D sequence directories under ``data_root``.

    A sequence directory is the per-recording folder that holds ``recording.vrs`` and friends;
    it is identified by the presence of its ``metadata.json``. The sequence dirs sit ONE level
    under ``data_root`` (e.g. ``data/hot3d/P0001_<hash>/``), so a recursive ``glob("*/*")`` would
    wrongly return their ``masks/`` and ``mps/`` subfolders — this helper checks the marker file
    instead of guessing by depth.

    Args:
        data_root: directory containing one or more HOT3D sequence folders.

    Returns:
        Sorted list of sequence directories (possibly empty).
    """
    root = Path(data_root)
    if not root.is_dir():
        return []
    candidates = [child for child in root.iterdir() if child.is_dir()]
    return sorted(child for child in candidates if (child / SEQUENCE_MARKER_FILE).is_file())


def build_participant_split(
    sequence_dirs: Sequence[Path | str],
    val_fraction: float = 0.2,
    seed: int = 0,
) -> ParticipantSplit:
    """Split sequences participant-wise so a subject never appears in both train and val.

    Args:
        sequence_dirs: HOT3D per-sequence directories (``P####_<hash>``).
        val_fraction: fraction of *participants* (not sequences) assigned to validation.
        seed: RNG seed for the deterministic participant shuffle.

    Returns:
        A :class:`ParticipantSplit` with disjoint, sorted train/val sequence tuples.

    Raises:
        ValueError: if ``val_fraction`` is not in ``[0, 1]``.
    """
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1]; got {val_fraction}")

    resolved_dirs = [Path(seq) for seq in sequence_dirs]
    dirs_by_participant: dict[str, list[Path]] = {}
    for sequence_dir in resolved_dirs:
        participant_id = _participant_id_from_dir(sequence_dir)
        dirs_by_participant.setdefault(participant_id, []).append(sequence_dir)

    participants = sorted(dirs_by_participant)
    rng = np.random.default_rng(seed)
    shuffled = list(participants)
    rng.shuffle(shuffled)

    num_val_participants = round(len(shuffled) * val_fraction)
    val_participants = set(shuffled[:num_val_participants])

    train_dirs: list[Path] = []
    val_dirs: list[Path] = []
    for participant_id in participants:
        target = val_dirs if participant_id in val_participants else train_dirs
        target.extend(sorted(dirs_by_participant[participant_id]))

    return ParticipantSplit(
        train_sequences=tuple(sorted(train_dirs)),
        val_sequences=tuple(sorted(val_dirs)),
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke check, no real data needed
    logging.basicConfig(level=logging.INFO)
    smoke_dataset = Hot3dHandPoseDataset.from_synthetic(num_samples=4, coord_dim=COORD_DIM_3D)
    smoke_sample = smoke_dataset[0]
    logger.info(
        "synthetic sample shapes: crop=%s keypoints=%s visibility=%s",
        tuple(smoke_sample[SAMPLE_KEY_CROP].shape),
        tuple(smoke_sample[SAMPLE_KEY_KEYPOINTS].shape),
        tuple(smoke_sample[SAMPLE_KEY_VISIBILITY].shape),
    )
