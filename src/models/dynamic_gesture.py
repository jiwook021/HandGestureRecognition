"""Temporal dynamic (motion) gesture classifiers over keypoint sequences.

Unlike the keypoint estimators (which consume image clips and emit per-frame poses) and the static
gesture classifier (one crop -> one class), these models consume a clip of FLATTENED 2-D keypoints
``[B, T, 42]`` (crop-relative, normalized to ``[0, 1]``) and emit ONE class per clip
``[B, num_dynamic_gesture_classes]``. They model the *motion* of the hand over time (zoom, click,
swipe) rather than a single-frame pose.

A shared :class:`KeypointFrontEnd` embeds each frame's 42-D keypoint vector to a hidden width; the
GRU and Transformer variants then aggregate over time and pool to a single clip vector before a
linear classification head. The temporal cores mirror the style of ``src.models.gru`` /
``src.models.transformer`` (causal GRU / causal :class:`~torch.nn.TransformerEncoder`) but with the
keypoint front-end replacing the image-crop encoder. :class:`TemporalPositionalEncoding` is reused
verbatim from the transformer module so the positional table is defined once.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.contracts import NUM_KEYPOINTS, TWO_HAND_FEATURE_DIM
from src.models.base import COORD_DIM_2D, BaseEstimator, ModelConfig, register
from src.models.transformer import TemporalPositionalEncoding

# The dynamic-gesture clip is always 2-D keypoints per the contract (``[B, T, 42]``): 21 keypoints
# times the 2 coordinate dims. This is fixed at 2-D regardless of the pose model's ``coord_dim``
# (the rule detector and the live worker feed 2-D crop-relative keypoints), so it is tied to the
# named 2-D constant — never to ``config.coord_dim``.
KEYPOINT_FEATURE_DIM: int = NUM_KEYPOINTS * COORD_DIM_2D  # 21 * 2 == 42

# A bidirectional RNN concatenates a forward and a backward pass, doubling the feature width.
_BIDIRECTIONAL_FEATURE_FACTOR: int = 2

# The per-frame keypoint embedding is two linear layers with a ReLU between; the inner width equals
# the requested hidden width so no extra dimension constant leaks into the body.
_FRONT_END_NUM_LAYERS: int = 2


class KeypointFrontEnd(nn.Module):
    """Per-frame keypoint embedding: ``[B, T, 42] -> [B, T, hidden]``.

    A small MLP applied independently to each frame's flattened 21*2 keypoint vector, lifting the
    raw coordinates to the temporal core's hidden width. Shared by both dynamic-gesture variants so
    the keypoint front-end is defined exactly once.
    """

    def __init__(self, hidden_width: int, dropout: float) -> None:
        super().__init__()
        self._embed = nn.Sequential(
            nn.Linear(KEYPOINT_FEATURE_DIM, hidden_width),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_width, hidden_width),
        )

    def forward(self, keypoint_clip: Tensor) -> Tensor:
        # keypoint_clip: [B, T, 42] -> embedded: [B, T, hidden]
        """Embed each frame's flattened keypoint vector to the temporal-core hidden width."""
        return self._embed(keypoint_clip)


@register("dynamic_gru")
class DynamicGruClassifier(BaseEstimator):
    """Keypoint front-end -> causal GRU -> last timestep -> linear -> one class per clip.

    Consumes a flattened-keypoint clip ``[B, T, 42]`` and emits clip-level logits
    ``[B, num_dynamic_gesture_classes]`` (NOT per-frame). ``bidirectional`` stays ``False`` (the
    config default) so the model is causal and matches streaming inference.
    """

    temporal: bool = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._front_end = KeypointFrontEnd(config.hidden_size, config.dropout)
        # bidirectional=False is REQUIRED for live streaming: a bi-GRU peeks at future frames and
        # would not match the causal, past-only context available at inference time.
        self._gru = nn.GRU(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        hidden_size_out = config.hidden_size * (
            _BIDIRECTIONAL_FEATURE_FACTOR if config.bidirectional else 1
        )
        self._head = nn.Linear(hidden_size_out, config.num_dynamic_gesture_classes)

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, T, 42] -> logits: [B, num_dynamic_gesture_classes]
        """Classify the whole keypoint clip into one dynamic-gesture class (clip-level logits)."""
        embedded = self._front_end(inputs)  # [B, T, hidden]
        temporal_features, _ = self._gru(embedded)  # [B, T, hidden*(1|2)]
        last_step = temporal_features[:, -1, :]  # [B, hidden*(1|2)] (causal: last past frame)
        return self._head(last_step)  # [B, num_dynamic_gesture_classes]


@register("dynamic_transformer")
class DynamicTransformerClassifier(BaseEstimator):
    """Keypoint front-end + positional encoding -> causal Transformer -> last token -> linear.

    Consumes a flattened-keypoint clip ``[B, T, 42]`` and emits clip-level logits
    ``[B, num_dynamic_gesture_classes]`` (NOT per-frame). When ``config.causal`` is set (default) an
    upper-triangular ``-inf`` attention mask restricts each timestep to current+past frames, so the
    pooled last token sees only causal context (matches streaming inference).
    """

    temporal: bool = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._front_end = KeypointFrontEnd(config.d_model, config.dropout)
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
        self._head = nn.Linear(config.d_model, config.num_dynamic_gesture_classes)

    def _causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        # -> [T, T] additive float mask: 0 on/below diagonal, -inf above (future positions)
        """Upper-triangular ``-inf`` mask so each timestep attends to current+past frames only."""
        full = torch.full((seq_len, seq_len), float("-inf"), device=device)  # [T, T]
        return torch.triu(full, diagonal=1)  # zero the diagonal and below; -inf strictly above

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, T, 42] -> logits: [B, num_dynamic_gesture_classes]
        """Classify the whole keypoint clip into one dynamic-gesture class (clip-level logits)."""
        seq_len = inputs.shape[1]
        embedded = self._pos(self._front_end(inputs))  # [B, T, d_model]
        # attn_mask is [T, T] for causal models, else None.
        attn_mask = self._causal_mask(seq_len, inputs.device) if self._causal else None
        temporal_features = self._transformer(embedded, mask=attn_mask)  # [B, T, d_model]
        last_token = temporal_features[:, -1, :]  # [B, d_model] (causal: last past frame)
        return self._head(last_token)  # [B, num_dynamic_gesture_classes]


class TwoHandKeypointFrontEnd(nn.Module):
    """Per-frame two-hand keypoint embedding: ``[B, T, 84] -> [B, T, hidden]``.

    The two-hand analog of :class:`KeypointFrontEnd`: a small MLP applied independently to each
    frame's flattened two-hand keypoint vector (``TWO_HAND_FEATURE_DIM == 2 hands * 21 keypoints *
    2 coords``), lifting the raw coordinates to the temporal core's hidden width. Shared by both
    two-hand dynamic-gesture variants so the two-hand front-end is defined exactly once.
    """

    def __init__(self, hidden_width: int, dropout: float) -> None:
        super().__init__()
        self._embed = nn.Sequential(
            nn.Linear(TWO_HAND_FEATURE_DIM, hidden_width),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_width, hidden_width),
        )

    def forward(self, two_hand_keypoint_clip: Tensor) -> Tensor:
        # two_hand_keypoint_clip: [B, T, 84] -> embedded: [B, T, hidden]
        """Embed each frame's flattened two-hand keypoint vector to the hidden width."""
        return self._embed(two_hand_keypoint_clip)


@register("dynamic_gru_two_hand")
class DynamicGruTwoHandClassifier(BaseEstimator):
    """Two-hand front-end -> causal GRU -> last timestep -> linear -> one class per clip.

    The two-hand analog of :class:`DynamicGruClassifier`: consumes a flattened two-hand keypoint
    clip ``[B, T, 84]`` and emits clip-level logits ``[B, num_two_hand_gesture_classes]`` (NOT
    per-frame). ``bidirectional`` stays ``False`` (the config default) so the model is causal and
    matches streaming inference.
    """

    temporal: bool = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._front_end = TwoHandKeypointFrontEnd(config.hidden_size, config.dropout)
        # bidirectional=False is REQUIRED for live streaming: a bi-GRU peeks at future frames and
        # would not match the causal, past-only context available at inference time.
        self._gru = nn.GRU(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        hidden_size_out = config.hidden_size * (
            _BIDIRECTIONAL_FEATURE_FACTOR if config.bidirectional else 1
        )
        self._head = nn.Linear(hidden_size_out, config.num_two_hand_gesture_classes)

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, T, 84] -> logits: [B, num_two_hand_gesture_classes]
        """Classify the whole two-hand keypoint clip into one interaction class (clip logits)."""
        embedded = self._front_end(inputs)  # [B, T, hidden]
        temporal_features, _ = self._gru(embedded)  # [B, T, hidden*(1|2)]
        last_step = temporal_features[:, -1, :]  # [B, hidden*(1|2)] (causal: last past frame)
        return self._head(last_step)  # [B, num_two_hand_gesture_classes]


@register("dynamic_transformer_two_hand")
class DynamicTransformerTwoHandClassifier(BaseEstimator):
    """Two-hand front-end + positional encoding -> causal Transformer -> last token -> linear.

    The two-hand analog of :class:`DynamicTransformerClassifier`: consumes a flattened two-hand
    keypoint clip ``[B, T, 84]`` and emits clip-level logits ``[B, num_two_hand_gesture_classes]``
    (NOT per-frame). When ``config.causal`` is set (default) an upper-triangular ``-inf`` attention
    mask restricts each timestep to current+past frames, so the pooled last token sees only causal
    context (matches streaming inference).
    """

    temporal: bool = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._front_end = TwoHandKeypointFrontEnd(config.d_model, config.dropout)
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
        self._head = nn.Linear(config.d_model, config.num_two_hand_gesture_classes)

    def _causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        # -> [T, T] additive float mask: 0 on/below diagonal, -inf above (future positions)
        """Upper-triangular ``-inf`` mask so each timestep attends to current+past frames only."""
        full = torch.full((seq_len, seq_len), float("-inf"), device=device)  # [T, T]
        return torch.triu(full, diagonal=1)  # zero the diagonal and below; -inf strictly above

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, T, 84] -> logits: [B, num_two_hand_gesture_classes]
        """Classify the whole two-hand keypoint clip into one interaction class (clip logits)."""
        seq_len = inputs.shape[1]
        embedded = self._pos(self._front_end(inputs))  # [B, T, d_model]
        # attn_mask is [T, T] for causal models, else None.
        attn_mask = self._causal_mask(seq_len, inputs.device) if self._causal else None
        temporal_features = self._transformer(embedded, mask=attn_mask)  # [B, T, d_model]
        last_token = temporal_features[:, -1, :]  # [B, d_model] (causal: last past frame)
        return self._head(last_token)  # [B, num_two_hand_gesture_classes]
