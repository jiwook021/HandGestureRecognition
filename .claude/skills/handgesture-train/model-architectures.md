# model-architectures.md

> Governed by the shared contract in **SKILL.md**. The canonical **21-keypoint MediaPipe-Hands
> layout** and the skeleton edges are defined ONCE there — this doc references those indices
> (0=WRIST, 1-4 THUMB, 5-8 INDEX, 9-12 MIDDLE, 13-16 RING, 17-20 PINKY) and never redefines them.

This is the authoritative design for `src/models/{cnn,gru,transformer}.py`, the shared keypoint
head, `train.py`, and `export_onnx.py`. Every model is a **direct coordinate regressor** for a
**single right hand** (no heatmaps, no MANO). `D = 2` (default) or `D = 3` from config.

---

## 1. Design goals & shared interface

All three models compose the **same** `KeypointHead` so `train.py` / `export_onnx.py` treat them
uniformly. CNN is single-frame; GRU/Transformer are per-frame over a clip but emit one keypoint
set **per frame**. No magic numbers — every dimension comes from a config dataclass.

```python
from dataclasses import dataclass
import torch, torch.nn as nn

@dataclass(frozen=True)
class ModelConfig:
    num_keypoints: int = 21          # contract: fixed
    coord_dim: int = 2               # D: 2 (default) or 3
    in_channels: int = 3             # hand-crop channels (RGB; HOT3D mono -> 1)
    crop_size: int = 128             # square hand crop H == W (from data config)
    backbone: str = "mobilenet_lite" # feature extractor name
    feat_dim: int = 256              # F: per-frame feature width into head/temporal
    # temporal-only (GRU / Transformer)
    seq_len: int = 150               # T; export uses a dynamic axis, not this literal
    hidden_size: int = 256           # GRU hidden
    num_layers: int = 2
    bidirectional: bool = False      # see GRU section (causality)
    d_model: int = 256               # Transformer
    nhead: int = 8
    depth: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.1

    @property
    def out_dim(self) -> int:        # head output width = 21 * D
        return self.num_keypoints * self.coord_dim


class KeypointHead(nn.Module):
    """in_features -> [..., 21, D]. Shared by ALL models; the only place 21*D is materialized."""
    def __init__(self, in_features: int, cfg: ModelConfig):
        super().__init__()
        self.k, self.d = cfg.num_keypoints, cfg.coord_dim
        self.proj = nn.Linear(in_features, cfg.out_dim)   # -> 21*D

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [..., in_features]  ->  [..., 21, D]   (... = B  or  B,T)
        flat = self.proj(feat)                            # [..., 21*D]
        return flat.unflatten(-1, (self.k, self.d))       # [..., 21, D]


class BaseEstimator(nn.Module):
    """Abstract contract. Concrete models declare `temporal`; train/export branch on it."""
    temporal: bool
    def forward(self, x: torch.Tensor) -> torch.Tensor: raise NotImplementedError
    # CNN:          forward(x:    [B, C, H, W])     -> [B, 21, D]
    # GRU/Transf.:  forward(clip: [B, T, C, H, W])  -> [B, T, 21, D]
```

`train.py` keys behavior off `model.temporal`: temporal models get a `[B,T,...]` batch and a
per-frame loss reduced over `(B,T)`; the CNN gets `[B,...]`. Nothing downstream hardcodes 21 or D.

---

## 2. CNN — single-frame backbone

Input is a **fixed square hand crop** already produced by the canonical crop convention, so the
backbone never sees full frames or has to localize. For the **real-time C++ ONNX Runtime** target
(webcam, per-frame), prefer a **MobileNetV3-lite / EfficientNet-lite** stem; a small ResNet-18
stack is the heavier fallback when accuracy beats latency. Justification:

- **Receptive field vs crop:** with `crop_size=128`, a stride-32 backbone yields a `4x4` final
  map whose effective RF covers the whole crop — every keypoint (fingertips at the crop edge,
  wrist near center) is in context. No need for high-res heatmap decoders.
- **Why direct regression, not heatmaps here:** heatmaps need an upsampling decoder + argmax/
  soft-argmax post-processing — extra ops, larger output tensors (`21*64*64`), and argmax is
  awkward in ONNX/ORT. Direct regression is a single `Linear` after global pooling: tiny, fully
  static, trivially exportable, and fast on the edge target. We trade a little sub-pixel accuracy
  (recovered via wing loss) for a clean, real-time graph.

```python
class CNNEstimator(BaseEstimator):
    temporal = False
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.backbone = build_backbone(cfg)        # -> feature map [B, Cf, h, w]
        self.pool = nn.AdaptiveAvgPool2d(1)         # global pool -> [B, Cf, 1, 1]
        self.embed = nn.Linear(self.backbone.out_channels, cfg.feat_dim)  # -> F
        self.head = KeypointHead(cfg.feat_dim, cfg)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, F]   (reused by temporal models, see below)
        f = self.pool(self.backbone(x)).flatten(1)  # [B, Cf]
        return torch.relu(self.embed(f))            # [B, F]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))            # [B, 21, D]
```

**Coordinate normalization:** regress targets in **crop-relative `[0,1]`** (x,y divided by
`crop_size`); for 3D, z is in crop-relative metric units (mm) normalized per the data config.
`[0,1]` keeps targets scale/crop-size invariant, plays well with a sigmoid-free linear head, and
lets `handgesture-infer` map predictions back through the same crop affine. Apply optional
`sigmoid` only if you must hard-clamp to the crop; default is raw linear + wing loss.

---

## 3. GRU — temporal

Reuse the CNN backbone as a **shared per-frame encoder**, run the GRU over `T=150`, then apply the
**same `KeypointHead` per frame**. Output is per-frame: `[B, T, 21, D]`.

```python
class GRUEstimator(BaseEstimator):
    temporal = True
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = CNNEstimator(cfg).encode      # frame -> [B, F]  (shared backbone)
        self.gru = nn.GRU(cfg.feat_dim, cfg.hidden_size, cfg.num_layers,
                          batch_first=True, bidirectional=cfg.bidirectional,
                          dropout=cfg.dropout if cfg.num_layers > 1 else 0.0)
        out_h = cfg.hidden_size * (2 if cfg.bidirectional else 1)
        self.head = KeypointHead(out_h, cfg)

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = clip.shape
        flat = clip.reshape(B * T, C, H, W)          # encode all frames at once
        feats = self.encoder(flat).reshape(B, T, -1) # [B, T, F]
        seq, _ = self.gru(feats)                     # [B, T, hidden*(1|2)]
        return self.head(seq)                        # [B, T, 21, D]
```

- **Hidden size / layers:** `hidden_size=256`, `num_layers=2` is a good default for 150-frame
  hand-motion clips; go to 512/3 only if val MPJPE/PCK plateaus.
- **Bidirectionality trade-off:** **bi-GRU is non-causal** — it peeks at future frames. Fine for
  **offline HOT3D training/eval** (whole clip available) and usually lowers error, but it does
  **not match live inference**, where only past frames exist. For a model you intend to deploy in
  `handgesture-infer`, set `bidirectional=False` (causal) so train/infer distributions agree, or
  train a streaming variant. Keep this a config flag, not a hardcoded choice.
- **Packing / statefulness:** training clips are fixed-length, so `pack_padded_sequence` is
  unnecessary; only pack if you batch variable-length clips. Pass `h_0=None` (zero state) per clip
  in training. **Live inference** carries hidden state across frames — that is the infer worker's
  concern, not the exported graph.
- **ONNX:** `nn.GRU` exports cleanly; make the **time axis dynamic** (see §6). Do not rely on the
  literal `T=150` inside the graph.

---

## 4. Transformer — temporal

Same per-frame encoder -> `[B, T, F]`, add **temporal positional encoding**, run a
`TransformerEncoder` stack, then the per-frame head.

```python
class TemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = sinusoidal_table(max_len, d_model)      # [max_len, d_model], precomputed
        self.register_buffer("pe", pe, persistent=False)
    def forward(self, x):                            # x: [B, T, d_model]
        return x + self.pe[: x.size(1)].unsqueeze(0)

class TransformerEstimator(BaseEstimator):
    temporal = True
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = CNNEstimator(cfg).encode      # frame -> [B, F]
        self.proj_in = nn.Linear(cfg.feat_dim, cfg.d_model)
        self.pos = TemporalPositionalEncoding(cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.nhead, cfg.ffn_dim, cfg.dropout,
            batch_first=True, norm_first=True)       # batch_first -> [B,T,d]; norm_first stabler
        self.tx = nn.TransformerEncoder(layer, cfg.depth)
        self.head = KeypointHead(cfg.d_model, cfg)

    def forward(self, clip: torch.Tensor, attn_mask=None) -> torch.Tensor:
        B, T, C, H, W = clip.shape
        feats = self.encoder(clip.reshape(B * T, C, H, W)).reshape(B, T, -1)
        x = self.pos(self.proj_in(feats))            # [B, T, d_model]
        x = self.tx(x, mask=attn_mask)               # [B, T, d_model]
        return self.head(x)                          # [B, T, 21, D]
```

- **Sizing:** `d_model=256`, `nhead=8` (head dim 32), `depth=4`, `ffn_dim=1024`, `dropout=0.1`.
  This is plenty for `T=150`; deepen before widening if underfitting.
- **Cost:** self-attention is `O(T^2)` = `150^2 ≈ 22.5k` — negligible, no need for sparse/linear
  attention.
- **Causal masking:** unmasked (full) attention is non-causal like bi-GRU. If the deployment is
  streaming, pass a causal `attn_mask` (upper-triangular `-inf`) during training so train matches
  live inference; otherwise leave `None` for offline.
- **ONNX:** prefer the **standard `nn.TransformerEncoderLayer`** with `norm_first=True`; it lowers
  to ORT-friendly ops. If you write a custom layer, use plain `nn.MultiheadAttention` / matmul /
  softmax / layernorm only. Avoid `nn.Transformer` autocast tricks, fused SDPA flags, and
  boolean-mask edge cases that confuse the exporter; bake the positional table as a buffer (no
  Python-side `T` math in `forward`).

---

## 5. Keypoint head & losses

`KeypointHead` (§1) is the single `in_features -> 21*D -> [...,21,D]` projection. **2D vs 3D
flips only `cfg.coord_dim`** — the head, every model, the loss, and the metric read `D` from
config; nothing else changes.

**MSE baseline** (per coordinate, masked by per-keypoint visibility `m ∈ {0,1}`):

```python
def mse_loss(pred, gt, vis):   # pred,gt: [...,21,D]   vis: [...,21]
    err = ((pred - gt) ** 2).sum(-1)           # [...,21]
    return (err * vis).sum() / vis.sum().clamp_min(1)
```

**Wing loss** (sharper small-error localization — recommended over MSE for fingertips). For
per-coordinate error `x = |pred - gt|`, with width `w` and curvature `eps`:

```
wing(x) = w * ln(1 + x / eps)        if x <  w
        = x - C                       if x >= w,   where C = w - w*ln(1 + w/eps)
```

`w≈10, eps≈2` when coords are in **pixels**; scale `w,eps` down (e.g. `/crop_size`) if regressing
in `[0,1]`. Wing keeps gradients strong for the many small errors while staying linear on outliers.

**Optional bone-length consistency** (structure prior, uses the skeleton edges from SKILL.md):

```python
EDGES = [(0,1),(1,2),(2,3),(3,4),  (0,5),(5,6),(6,7),(7,8),
         (0,9),(9,10),(10,11),(11,12), (0,13),(13,14),(14,15),(15,16),
         (0,17),(17,18),(18,19),(19,20)]
def bone_loss(pred, gt):       # encourage predicted bone lengths to match GT
    pi, pj = zip(*EDGES)
    bl = lambda p: (p[..., list(pi), :] - p[..., list(pj), :]).norm(dim=-1)  # [...,20]
    return (bl(pred) - bl(gt)).abs().mean()
# total = wing(pred,gt,vis) + lambda_bone * bone_loss(pred,gt)   (lambda ~0.1)
```

**Metrics:**
- **PCK@τ (2D):** fraction of keypoints with `||pred - gt||_2 < τ`, τ a fraction of a reference
  (e.g. `0.2 * hand bbox size`, or τ in normalized `[0,1]` units). Report mean over keypoints and
  frames; higher is better.
- **MPJPE (3D, mm):** mean over keypoints of `||pred - gt||_2` after mapping back to metric mm;
  lower is better. Optionally report **PA-MPJPE** (Procrustes-aligned) to factor out global pose.

---

## 6. ONNX export contract

Export must match what `handgesture-infer`'s ORT session expects: **named dynamic axes** for
batch (all models) and sequence length (temporal models). Suggested **opset 17** (covers GRU,
MultiheadAttention, layernorm). `do_constant_folding=True`.

```python
# CNN: batch dynamic only --------------------------------------------------
dummy = torch.randn(1, cfg.in_channels, cfg.crop_size, cfg.crop_size)
torch.onnx.export(model, dummy, "cnn.onnx", opset_version=17,
    input_names=["hand_crop"], output_names=["keypoints"],
    dynamic_axes={"hand_crop": {0: "batch"},
                  "keypoints": {0: "batch"}})

# GRU / Transformer: batch + sequence dynamic ------------------------------
dummy = torch.randn(1, cfg.seq_len, cfg.in_channels, cfg.crop_size, cfg.crop_size)
torch.onnx.export(model, dummy, "gru.onnx", opset_version=17,
    input_names=["hand_clip"], output_names=["keypoints"],
    dynamic_axes={"hand_clip":  {0: "batch", 1: "seq"},
                  "keypoints":  {0: "batch", 1: "seq"}})
```

- **Ops to avoid:** Python-side control flow that depends on `T`; `argmax`/soft-argmax decoders
  (none here — we regress directly); fused SDPA / flash flags; `.item()` / numpy in `forward`;
  boolean attention masks (use additive float masks). Keep the positional table a registered
  buffer so no `T` arithmetic enters the graph.
- **Output shape:** export emits `[batch,21,D]` (CNN) / `[batch,seq,21,D]` (temporal). Confirm the
  ORT session reads these names/ranks; if infer wants flat `[...,21*D]`, do the unflatten C++-side
  or add a config flag — but the default exported shape is `[...,21,D]`.

---

## 7. Scalability / readability patterns

- **Registry / factory keyed by name** — `train.py` and `export_onnx.py` build models by string:

```python
MODEL_REGISTRY: dict[str, type[BaseEstimator]] = {}
def register(name):
    def deco(cls): MODEL_REGISTRY[name] = cls; return cls
    return deco

@register("cnn")        # class CNNEstimator ...
@register("gru")        # class GRUEstimator ...
@register("transformer")# class TransformerEstimator ...
def build_model(name: str, cfg: ModelConfig) -> BaseEstimator:
    return MODEL_REGISTRY[name](cfg)
```

- **Config dataclasses** carry every dimension (§1) — no literals in model bodies. 2D/3D is one
  field (`coord_dim`); seq length is a dynamic ONNX axis, not a baked constant.
- **Shared encoder reuse:** GRU and Transformer both call `CNNEstimator(cfg).encode`, so the
  backbone is defined once and improvements propagate to all three.
- **Shapes documented at every `forward`** as `# [B,T,C,H,W] -> [B,T,21,D]` comments; the head is
  the *only* place `21*D` appears.
- **Adding a 4th model (e.g. TCN):** subclass `BaseEstimator`, set `temporal`, reuse `.encode` +
  `KeypointHead`, add one `@register("tcn")`. `train.py` / `export_onnx.py` need **zero** changes —
  they dispatch on the registry and `model.temporal`.
