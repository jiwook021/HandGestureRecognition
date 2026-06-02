"""Single-frame CNN hand-pose estimator and the shared per-frame backbone.

This module defines two pinned symbols imported by the rest of ``src/models/``:

* :class:`HandCropEncoder` — a self-contained, MobileNet-style separable-convolution backbone that
  maps one hand crop ``[B, C, H, W]`` to a per-frame feature vector ``[B, feat_dim]``. The GRU and
  Transformer estimators import THIS class as their shared per-frame encoder, so the backbone is
  defined once and improvements propagate to all three models. It depends only on
  :class:`~src.models.base.ModelConfig` (no torchvision pretrained weights, no network access).
* :class:`CnnEstimator` — the registered (``"cnn"``) single-frame estimator. It composes a
  :class:`HandCropEncoder` with the shared :class:`~src.models.base.KeypointHead` and regresses one
  keypoint set per crop: ``[B, C, H, W] -> [B, K, D]``.

The frozen :class:`ModelConfig` is authoritative and cannot carry backbone-topology fields, so the
stage widths / kernel sizes / strides of the backbone live as named module-level constants here
(named, never bare literals). Only genuine contract dimensions — ``in_channels`` and ``feat_dim`` —
are pulled from config; ``AdaptiveAvgPool2d(1)`` keeps the encoder input-size agnostic, so no
dependency on ``crop_size`` is needed.
"""

from __future__ import annotations

import logging

import torch
from einops import rearrange
from torch import Tensor, nn

from src.models.base import BaseEstimator, KeypointHead, ModelConfig, register

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Backbone topology (named constants — ModelConfig is frozen and cannot carry these).            #
# A MobileNet-lite separable-conv stack: a strided 3x3 stem, then depthwise-separable stages.     #
# With these strides a 128x128 crop reduces by 32x to a 4x4 map whose receptive field covers the  #
# whole crop, so every keypoint (edge fingertips, center wrist) is in context before global pool. #
# --------------------------------------------------------------------------------------------- #
STEM_OUT_CHANNELS: int = 16  # channels after the strided 3x3 entry convolution
STEM_KERNEL_SIZE: int = 3
STEM_STRIDE: int = 2
SEPARABLE_KERNEL_SIZE: int = 3

# Each stage is (out_channels, stride) for a depthwise-separable block. Strides multiply with the
# stem stride to a total downsample of 2 * 2 * 1 * 2 * 1 * 2 * 1 = 32x.
SEPARABLE_STAGES: tuple[tuple[int, int], ...] = (
    (32, 2),
    (64, 1),
    (128, 2),
    (128, 1),
    (256, 2),
    (256, 1),
)

# Final convolutional width feeding the global pool + embedding projection (last stage out width).
LAST_CONV_CHANNELS: int = SEPARABLE_STAGES[-1][0]

# nn.Conv2d padding that keeps spatial size for an odd kernel of side ``k`` is ``k // 2``.
KERNEL_HALF: int = 2

# --------------------------------------------------------------------------------------------- #
# Optional torchvision PRETRAINED backbones (selected by ``ModelConfig.backbone``).             #
# The default ``mobilenet_lite`` path above needs no torchvision and no network; the pretrained  #
# branches lazy-import torchvision so that dependency is only paid when actually requested.       #
# --------------------------------------------------------------------------------------------- #
BACKBONE_MOBILENET_LITE: str = "mobilenet_lite"  # from-scratch default (this module's own stack)
BACKBONE_MOBILENET_V3: str = "mobilenet_v3_large"  # torchvision MobileNetV3-Large (ImageNet)
BACKBONE_RESNET18: str = "resnet18"  # torchvision ResNet-18 (ImageNet)

# Channel width of each pretrained trunk's final feature map (fed to the global pool + projection).
MOBILENET_V3_FEAT: int = 960  # mobilenet_v3_large ``.features`` output channels
RESNET18_FEAT: int = 512  # resnet18 layer4 output channels

# ImageNet normalization stats (RGB). The live worker feeds [0,1] RGB crops, so the pretrained
# branches normalize INSIDE ``forward`` via registered buffers (travels into the ONNX graph).
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# ResNet exposes avgpool + fc as its final two children; dropping them leaves the conv trunk.
_RESNET_TRUNK_TAIL_DROP: int = 2


def _conv_bn_relu(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
) -> nn.Sequential:
    """Standard ``conv -> batchnorm -> ReLU`` block (used for the strided entry stem)."""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=kernel_size // KERNEL_HALF,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _separable_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
) -> nn.Sequential:
    """Depthwise-separable convolution: a grouped depthwise conv then a 1x1 pointwise conv.

    Each sub-conv is followed by batchnorm + ReLU (the MobileNet building block). This is far
    cheaper than a dense conv of the same receptive field, which matches the real-time edge target.
    """
    return nn.Sequential(
        # depthwise: one filter per input channel (groups == in_channels)
        nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=kernel_size // KERNEL_HALF,
            groups=in_channels,
            bias=False,
        ),
        nn.BatchNorm2d(in_channels),
        nn.ReLU(inplace=True),
        # pointwise: mix channels and project to ``out_channels``
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _imagenet_weights(weights_enum: object) -> object | None:
    """Return ``weights_enum`` (triggers a download on use) or ``None`` if offline use is forced.

    The actual download happens when the model is constructed with these weights, not here; this
    indirection keeps the offline fallback in one place. Always returns the enum — the caller wraps
    construction in a try/except so a blocked download degrades to randomly-initialized weights.
    """
    return weights_enum


def _build_mobilenet_v3_trunk(feat_dim: int) -> tuple[nn.Module, nn.Module]:
    """Build the (conv trunk, projection) for the torchvision MobileNetV3-Large backbone.

    Returns ``mobilenet_v3_large(...).features`` and a ``Linear(MOBILENET_V3_FEAT, feat_dim)``.
    Lazy-imports torchvision so the default ``mobilenet_lite`` path never requires it. If the
    pretrained-weights download is blocked (offline CI), falls back to ``weights=None`` and logs.
    """
    import torchvision

    weights = _imagenet_weights(torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    try:
        trunk = torchvision.models.mobilenet_v3_large(weights=weights).features
    except (OSError, RuntimeError) as exc:
        logger.warning(
            "mobilenet_v3_large pretrained weights unavailable (%s); using random init", exc
        )
        trunk = torchvision.models.mobilenet_v3_large(weights=None).features
    return trunk, nn.Linear(MOBILENET_V3_FEAT, feat_dim)


def _build_resnet18_trunk(feat_dim: int) -> tuple[nn.Module, nn.Module]:
    """Build the (conv trunk, projection) for the torchvision ResNet-18 backbone.

    Returns the children up to (and including) the last conv block (avgpool + fc dropped) and a
    ``Linear(RESNET18_FEAT, feat_dim)``. Lazy-imports torchvision; offline-blocked downloads fall
    back to ``weights=None`` with a logged warning.
    """
    import torchvision

    weights = _imagenet_weights(torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    try:
        net = torchvision.models.resnet18(weights=weights)
    except (OSError, RuntimeError) as exc:
        logger.warning("resnet18 pretrained weights unavailable (%s); using random init", exc)
        net = torchvision.models.resnet18(weights=None)
    trunk = nn.Sequential(*list(net.children())[:-_RESNET_TRUNK_TAIL_DROP])
    return trunk, nn.Linear(RESNET18_FEAT, feat_dim)


class HandCropEncoder(nn.Module):
    """Shared per-frame backbone: ``[B, C, H, W] -> [B, feat_dim]``.

    By default a self-contained MobileNet-style separable-conv stack (``mobilenet_lite``) followed
    by global average pooling and a linear projection to ``config.feat_dim``. ``config.backbone``
    may instead select a torchvision pretrained trunk (``mobilenet_v3_large`` / ``resnet18``); those
    branches ImageNet-normalize the [0,1] RGB input inside :meth:`forward` via registered buffers so
    the normalization travels into the exported ONNX graph. Reused verbatim by the GRU and
    Transformer estimators as their per-frame feature extractor, so it depends only on
    :class:`ModelConfig` (and, for the pretrained branches only, torchvision).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._backbone_name = config.backbone
        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pool -> [B, Cf, 1, 1] (input agnostic)

        if config.backbone == BACKBONE_MOBILENET_V3:
            self.trunk, self.embed = _build_mobilenet_v3_trunk(config.feat_dim)
            self.activation = nn.Identity()
            self._register_imagenet_buffers()
        elif config.backbone == BACKBONE_RESNET18:
            self.trunk, self.embed = _build_resnet18_trunk(config.feat_dim)
            self.activation = nn.Identity()
            self._register_imagenet_buffers()
        else:
            # Default / fallback: from-scratch MobileNet-lite (no torchvision, no network).
            # Submodule names (``stem`` / ``stages`` / ``embed``) are pinned for state_dict
            # compatibility with existing lite-backbone checkpoints (CNN / GRU / Transformer).
            self.stem = _conv_bn_relu(
                config.in_channels, STEM_OUT_CHANNELS, STEM_KERNEL_SIZE, STEM_STRIDE
            )
            stages: list[nn.Module] = []
            prev_channels = STEM_OUT_CHANNELS
            for stage_channels, stage_stride in SEPARABLE_STAGES:
                stages.append(
                    _separable_conv(
                        prev_channels, stage_channels, SEPARABLE_KERNEL_SIZE, stage_stride
                    )
                )
                prev_channels = stage_channels
            self.stages = nn.Sequential(*stages)
            self.embed = nn.Linear(LAST_CONV_CHANNELS, config.feat_dim)  # -> F
            self.activation = nn.ReLU(inplace=True)

    def _register_imagenet_buffers(self) -> None:
        """Register ImageNet mean/std as [1, 3, 1, 1] buffers for in-graph input normalization."""
        mean = torch.tensor(IMAGENET_MEAN).view(1, len(IMAGENET_MEAN), 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, len(IMAGENET_STD), 1, 1)
        self.register_buffer("imagenet_mean", mean, persistent=False)
        self.register_buffer("imagenet_std", std, persistent=False)

    def forward(self, frames: Tensor) -> Tensor:
        # frames: [B, C, H, W] -> features: [B, F]
        """Extract a per-frame feature vector from a single hand crop.

        The default ``mobilenet_lite`` path consumes the [0,1] crop unchanged. The pretrained
        branches ImageNet-normalize first (inside the graph) so the live worker keeps feeding [0,1].
        """
        if self._backbone_name in (BACKBONE_MOBILENET_V3, BACKBONE_RESNET18):
            normalized = (frames - self.imagenet_mean) / self.imagenet_std  # in-graph ImageNet norm
            feature_map = self.trunk(normalized)  # [B, Cf, h, w]
        else:
            # mobilenet_lite (and any unknown name -> fallback): unchanged from-scratch path.
            feature_map = self.stages(self.stem(frames))  # [B, Cf, h, w]
        pooled = rearrange(self.pool(feature_map), "b c 1 1 -> b c")  # [B, Cf]
        return self.activation(self.embed(pooled))  # [B, F]


@register("cnn")
class CnnEstimator(BaseEstimator):
    """Single-frame hand-pose estimator: ``[B, C, H, W] -> [B, K, D]``.

    Composes a :class:`HandCropEncoder` (shared backbone) with the shared
    :class:`KeypointHead`. ``temporal`` is ``False`` so ``train.py`` / ``export_onnx.py`` feed it
    per-crop batches rather than clips.
    """

    temporal: bool = False

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = HandCropEncoder(config)
        self.head = KeypointHead(in_features=config.feat_dim, config=config)

    def encode(self, frames: Tensor) -> Tensor:
        # frames: [B, C, H, W] -> features: [B, F]
        """Per-frame feature extraction, delegated to the shared backbone."""
        return self.encoder(frames)

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: [B, C, H, W] -> keypoints: [B, K, D]
        """Regress 2D/3D hand keypoints from a single right-hand crop."""
        return self.head(self.encode(inputs))
