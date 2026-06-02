"""Temporal Transformer hand-pose estimator.

Composes the shared per-frame :class:`~src.models.cnn.HandCropEncoder` backbone (one feature
vector per frame), a precomputed sinusoidal positional encoding, an
:class:`torch.nn.TransformerEncoder` stack over the time axis, and the single shared
:class:`~src.models.base.KeypointHead` applied per timestep. A clip ``[B, T, C, H, W]`` is mapped
to per-frame keypoints ``[B, T, K, D]``.

The backbone is NOT redefined here; the Transformer reuses ``HandCropEncoder`` so backbone
improvements propagate to every model. ``KeypointHead`` is the only place ``num_keypoints *
coord_dim`` is materialized, so 2D-vs-3D flips by a single config field.

Causality: when ``config.causal`` is set (the default), an upper-triangular ``-inf`` attention
mask is built so each timestep attends only to current and past frames. This matches live
streaming inference (no future leakage), so training and deployment see the same context. The
positional table is baked as a buffer and ``nn.TransformerEncoderLayer(norm_first=True)`` is used
so the graph lowers to ONNX-Runtime-friendly ops.
"""

from __future__ import annotations

import math

import torch
from einops import rearrange
from torch import Tensor, nn

from src.models.base import BaseEstimator, KeypointHead, ModelConfig, register
from src.models.cnn import HandCropEncoder

# Upper bound for the precomputed positional table; the time axis is dynamic at run/export time,
# so we size the buffer generously once and slice it to the actual T in forward (no Python-side T
# arithmetic baked into the graph beyond a plain slice).
MAX_POSITIONS: int = 4096

# Sinusoidal-encoding constants (the classic "Attention Is All You Need" table). Named so no bare
# literal appears in the body; the wavelength geometric progression spans 2*pi .. WAVELENGTH_BASE.
WAVELENGTH_BASE: float = 10000.0
SINUSOID_STRIDE: int = 2  # even indices take sin, odd indices take cos


def _sinusoidal_table(max_len: int, d_model: int) -> Tensor:
    """Precompute the ``[max_len, d_model]`` sinusoidal positional-encoding table.

    Even feature indices hold ``sin``, odd indices hold ``cos``, with geometrically spaced
    wavelengths. Computed once at construction time and stored as a buffer, so ``forward`` only
    slices it (no trig in the graph).
    """
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)  # [max_len, 1]
    even_indices = torch.arange(0, d_model, SINUSOID_STRIDE, dtype=torch.float32)  # [d_model/2]
    div_term = torch.exp(-math.log(WAVELENGTH_BASE) * even_indices / d_model)  # [d_model/2]
    table = torch.zeros(max_len, d_model)  # [max_len, d_model]
    angles = positions * div_term  # [max_len, d_model/2]
    table[:, 0::SINUSOID_STRIDE] = torch.sin(angles)
    table[:, 1::SINUSOID_STRIDE] = torch.cos(angles)
    return table


class TemporalPositionalEncoding(nn.Module):
    """Add a precomputed sinusoidal positional encoding over the time axis.

    The table is registered as a non-persistent buffer (recomputed deterministically on load), so
    ONNX export bakes a constant rather than tracing Python-side ``T`` math.
    """

    def __init__(self, d_model: int, max_len: int = MAX_POSITIONS) -> None:
        super().__init__()
        self.register_buffer("table", _sinusoidal_table(max_len, d_model), persistent=False)

    def forward(self, sequence: Tensor) -> Tensor:
        # sequence: [B, T, d_model] -> [B, T, d_model]
        """Add the positional table (sliced to the input length) to the sequence."""
        seq_len = sequence.shape[1]
        positional = rearrange(self.table[:seq_len], "t d -> 1 t d")  # [1, T, d_model]
        return sequence + positional


@register("transformer")
class TransformerEstimator(BaseEstimator):
    """Per-frame CNN encoder -> positional encoding -> Transformer over time -> per-frame head.

    Emits one keypoint set per input frame: clip ``[B, T, C, H, W] -> [B, T, K, D]``. When
    ``config.causal`` is set, a causal attention mask restricts each frame to current+past context.
    """

    temporal = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._encoder = HandCropEncoder(config)  # shared per-frame backbone: [B,C,H,W]->[B,F]
        # Match feature width to the Transformer width; identity when feat_dim == d_model so no
        # needless projection is added.
        self._proj_in: nn.Module = (
            nn.Linear(config.feat_dim, config.d_model)
            if config.feat_dim != config.d_model
            else nn.Identity()
        )
        self._pos = TemporalPositionalEncoding(config.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            batch_first=True,  # [B, T, d_model]
            norm_first=True,  # pre-LN: stabler training, ORT-friendly lowering
        )
        self._transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.depth)
        self._causal = config.causal
        self._head = KeypointHead(in_features=config.d_model, config=config)

    def encode(self, frames: Tensor) -> Tensor:
        # frames: [B, C, H, W] -> features: [B, F]
        """Per-frame feature extraction delegated to the shared :class:`HandCropEncoder`."""
        return self._encoder(frames)

    def _causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        # -> [T, T] additive float mask: 0 on/below diagonal, -inf above (future positions)
        """Upper-triangular ``-inf`` mask so each timestep attends to current+past frames only."""
        full = torch.full((seq_len, seq_len), float("-inf"), device=device)  # [T, T]
        return torch.triu(full, diagonal=1)  # zero the diagonal and below; -inf strictly above

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, T, C, H, W] -> keypoints: [B, T, K, D]
        """Regress per-frame hand keypoints from a right-hand crop clip."""
        seq_len = inputs.shape[1]
        frames = rearrange(inputs, "b t c h w -> (b t) c h w")  # [(B*T), C, H, W]
        frame_features = self.encode(frames)  # [(B*T), F]
        clip_features = rearrange(  # back to a time-major sequence
            frame_features, "(b t) f -> b t f", b=inputs.shape[0]
        )  # [B, T, F]
        embedded = self._pos(self._proj_in(clip_features))  # [B, T, d_model]
        # attn_mask is [T, T] for causal models, else None.
        attn_mask = self._causal_mask(seq_len, inputs.device) if self._causal else None
        temporal_features = self._transformer(embedded, mask=attn_mask)  # [B, T, d_model]
        return self._head(temporal_features)  # [B, T, K, D]
