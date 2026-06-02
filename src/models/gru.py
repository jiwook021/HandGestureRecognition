"""Temporal GRU hand-pose estimator.

Composes the shared per-frame :class:`~src.models.cnn.HandCropEncoder` backbone (one feature
vector per frame), an :class:`torch.nn.GRU` over the time axis, and the single shared
:class:`~src.models.base.KeypointHead` applied per timestep. A clip ``[B, T, C, H, W]`` is mapped
to per-frame keypoints ``[B, T, K, D]``.

The backbone is NOT redefined here; the GRU reuses ``HandCropEncoder`` so backbone improvements
propagate to every model. ``KeypointHead`` is the only place ``num_keypoints * coord_dim`` is
materialized, so 2D-vs-3D flips by a single config field.
"""

from __future__ import annotations

from einops import rearrange
from torch import Tensor, nn

from src.models.base import BaseEstimator, KeypointHead, ModelConfig, register
from src.models.cnn import HandCropEncoder

# A bidirectional RNN concatenates a forward and a backward pass, doubling the feature width.
_BIDIRECTIONAL_FEATURE_FACTOR: int = 2


@register("gru")
class GruEstimator(BaseEstimator):
    """Per-frame CNN encoder -> GRU over time -> per-frame keypoint head.

    Emits one keypoint set per input frame: clip ``[B, T, C, H, W] -> [B, T, K, D]``.
    """

    temporal = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._encoder = HandCropEncoder(config)  # shared per-frame backbone: [B,C,H,W]->[B,F]
        # bidirectional=False is REQUIRED for live streaming: a bi-GRU peeks at future frames and
        # would not match the causal, past-only context available at inference time. Keep the
        # config default (False); only flip it for offline-only HOT3D training/eval.
        self._gru = nn.GRU(
            input_size=config.feat_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        hidden_size_out = config.hidden_size * (
            _BIDIRECTIONAL_FEATURE_FACTOR if config.bidirectional else 1
        )
        self._head = KeypointHead(in_features=hidden_size_out, config=config)

    def encode(self, frames: Tensor) -> Tensor:
        # frames: [B, C, H, W] -> features: [B, F]
        """Per-frame feature extraction delegated to the shared :class:`HandCropEncoder`."""
        return self._encoder(frames)

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, T, C, H, W] -> keypoints: [B, T, K, D]
        """Regress per-frame hand keypoints from a right-hand crop clip."""
        frames = rearrange(inputs, "b t c h w -> (b t) c h w")  # [(B*T), C, H, W]
        frame_features = self.encode(frames)  # [(B*T), F]
        clip_features = rearrange(  # back to a time-major sequence
            frame_features, "(b t) f -> b t f", b=inputs.shape[0]
        )  # [B, T, F]
        temporal_features, _ = self._gru(clip_features)  # [B, T, hidden*(1|2)]
        return self._head(temporal_features)  # [B, T, K, D]
