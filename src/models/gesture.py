"""Discrete hand-gesture classifier built on the shared per-frame backbone.

:class:`GestureClassifier` reuses :class:`~src.models.cnn.HandCropEncoder` (the same MobileNet-style
backbone the pose CNN uses, pretrained-capable via ``config.backbone``) and adds a single linear
classification head, mapping one ``[B, C, H, W]`` hand crop to ``[B, num_gesture_classes]`` logits.
Sharing the backbone keeps the gesture model's input distribution identical to the pose model's, so
the live worker feeds both from the same ``[0, 1]`` RGB crop.
"""

from __future__ import annotations

from torch import Tensor, nn

from src.models.base import BaseEstimator, ModelConfig, register
from src.models.cnn import HandCropEncoder


@register("gesture_cnn")
class GestureClassifier(BaseEstimator):
    """Single-crop gesture classifier: ``[B, C, H, W] -> [B, num_gesture_classes]`` (logits).

    Composes a :class:`HandCropEncoder` (shared backbone) with a linear head over the contract's
    19 HaGRID classes. ``temporal`` is ``False`` so ``train.py`` feeds it per-crop batches.
    """

    temporal: bool = False

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = HandCropEncoder(config)
        self.head = nn.Linear(config.feat_dim, config.num_gesture_classes)

    def encode(self, frames: Tensor) -> Tensor:
        # frames: [B, C, H, W] -> features: [B, F]
        """Per-frame feature extraction, delegated to the shared backbone."""
        return self.encoder(frames)

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, C, H, W] -> logits: [B, num_gesture_classes]
        """Classify a single hand crop into one of the discrete gesture classes (logits)."""
        return self.head(self.encode(inputs))
