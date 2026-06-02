"""Shared model contract for the CNN / GRU / Transformer hand-pose estimators.

This is the import root for every model file under ``src/models/``. It defines the frozen
:class:`ModelConfig`, the abstract :class:`BaseEstimator` (with the shared per-frame ``encode``
contract that CNN implements and GRU/Transformer reuse), the single :class:`KeypointHead` (the
only place ``num_keypoints * coord_dim`` is materialized), and the model registry / factory.

It imports the canonical keypoint count and ONNX I/O names from :mod:`src.contracts` so there is
one source of truth; ``contracts`` must NOT import this module (no circular dependency).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from einops import rearrange
from torch import Tensor, nn

from src.contracts import (
    NUM_DYNAMIC_GESTURE_CLASSES,
    NUM_GESTURE_CLASSES,
    NUM_KEYPOINTS,
    NUM_TWO_HAND_INTERACTION_CLASSES,
)

# Sentinel coord dims (named so no bare literal appears when validating config).
COORD_DIM_2D: int = 2
COORD_DIM_3D: int = 3
IN_CHANNELS_RGB: int = 3


@dataclass(frozen=True)
class ModelConfig:
    """Every dimension and hyperparameter for a model — no literals live in model bodies.

    Populated from ``configs/*.yaml``. Frozen so it is never mutated after construction.
    ``num_keypoints`` defaults to the canonical contract constant so 21 is defined exactly once.
    """

    num_keypoints: int = NUM_KEYPOINTS  # contract: fixed at 21
    # Gesture-classifier head width; defaults to the contract's HaGRID v1 class count (19).
    num_gesture_classes: int = NUM_GESTURE_CLASSES
    # Dynamic (temporal) gesture head width; defaults to the contract's dynamic class count (8).
    num_dynamic_gesture_classes: int = NUM_DYNAMIC_GESTURE_CLASSES
    # Learned two-hand interaction head width; defaults to the contract's two-hand class count (6).
    num_two_hand_gesture_classes: int = NUM_TWO_HAND_INTERACTION_CLASSES
    coord_dim: int = COORD_DIM_2D  # D: 2 (default) or 3
    in_channels: int = IN_CHANNELS_RGB  # hand-crop channels (RGB; HOT3D mono -> 1)
    crop_size: int = 128  # square hand crop H == W (matches contracts.CROP_SIZE)

    backbone: str = "mobilenet_lite"  # per-frame feature extractor name
    feat_dim: int = 256  # F: per-frame feature width into head / temporal stack

    # Temporal-only (GRU / Transformer). ``seq_len`` is a default for dummy export only;
    # the exported graph marks the time axis dynamic and never bakes this literal.
    seq_len: int = 150  # T
    hidden_size: int = 256  # GRU hidden width
    num_layers: int = 2  # GRU layer count
    bidirectional: bool = False  # bi-GRU is non-causal; keep False for live-matching training
    causal: bool = True  # temporal models stay causal (train matches streaming inference)

    d_model: int = 256  # Transformer model width
    nhead: int = 8  # Transformer attention heads
    depth: int = 4  # Transformer encoder layers
    ffn_dim: int = 1024  # Transformer feed-forward width
    dropout: float = 0.1

    @property
    def out_dim(self) -> int:
        """Keypoint-head output width = ``num_keypoints * coord_dim`` (21 * D)."""
        return self.num_keypoints * self.coord_dim


class KeypointHead(nn.Module):
    """``[..., in_features] -> [..., 21, D]``. The ONLY place ``num_keypoints * coord_dim`` exists.

    Shared by ALL models; ``...`` is ``B`` for the CNN and ``B, T`` for the temporal models.
    """

    def __init__(self, in_features: int, config: ModelConfig) -> None:
        super().__init__()
        self._num_keypoints = config.num_keypoints
        self._coord_dim = config.coord_dim
        self.proj = nn.Linear(in_features, config.out_dim)

    def forward(self, features: Tensor) -> Tensor:
        # features: [..., in_features] -> keypoints: [..., K, D]   (... = B or B,T)
        flat_keypoints = self.proj(features)  # [..., K*D]
        return rearrange(
            flat_keypoints,
            "... (k d) -> ... k d",
            k=self._num_keypoints,
            d=self._coord_dim,
        )


class BaseEstimator(nn.Module, ABC):
    """Abstract contract every hand-pose model implements.

    Concrete models declare the class attribute :attr:`temporal`; ``train.py`` and
    ``export_onnx.py`` branch on it (temporal models take a ``[B, T, C, H, W]`` clip and emit
    ``[B, T, 21, D]``; the CNN takes ``[B, C, H, W]`` and emits ``[B, 21, D]``).

    The shared per-frame backbone contract is :meth:`encode`: ``[B, C, H, W] -> [B, feat_dim]``.
    The CNN implements it; the GRU and Transformer reuse the CNN's ``encode`` as their per-frame
    feature extractor, so the backbone is defined once and improvements propagate to all three.
    """

    temporal: bool

    def encode(self, frames: Tensor) -> Tensor:
        # frames: [B, C, H, W] -> features: [B, feat_dim]
        """Per-frame feature extraction shared across models.

        The CNN overrides this with its backbone + pooling + embedding. Temporal models do not
        override it; they call the CNN's bound ``encode``. The base raises so a model that forgot
        to wire an encoder fails fast rather than silently producing wrong shapes.
        """
        raise NotImplementedError("encode() must be provided by the CNN backbone")

    @abstractmethod
    def forward(self, inputs: Tensor) -> Tensor:
        # CNN:         inputs: [B, C, H, W]    -> keypoints: [B, 21, D]
        # GRU/Transf.: inputs: [B, T, C, H, W] -> keypoints: [B, T, 21, D]
        """Regress hand keypoints from a single crop (CNN) or a clip (temporal models)."""
        raise NotImplementedError


# --------------------------------------------------------------------------------------------- #
# Registry / factory keyed by name (train.py and export_onnx.py build models by string)         #
# --------------------------------------------------------------------------------------------- #
MODEL_REGISTRY: dict[str, type[BaseEstimator]] = {}


def register(
    name: str,
) -> Callable[[type[BaseEstimator]], type[BaseEstimator]]:
    """Class decorator registering a :class:`BaseEstimator` subclass under ``name``."""

    def decorator(cls: type[BaseEstimator]) -> type[BaseEstimator]:
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def build_model(name: str, config: ModelConfig) -> BaseEstimator:
    """Instantiate the registered model ``name`` with ``config``.

    Raises:
        KeyError: if ``name`` is not a registered model.
    """
    if name not in MODEL_REGISTRY:
        known = ", ".join(sorted(MODEL_REGISTRY)) or "<none registered>"
        raise KeyError(f"unknown model '{name}'; registered models: {known}")
    return MODEL_REGISTRY[name](config)
