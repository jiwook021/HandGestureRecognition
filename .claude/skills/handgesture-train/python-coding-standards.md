# Python Coding Standards — HOT3D Hand-Pose

All generated Python (models under `src/models/`, the data path `src/data/`, `src/train.py`, and
`src/export_onnx.py`) must comply with these rules without exception. Every Python codegen
subagent MUST be handed this file verbatim. It complements — never overrides — the architecture
and shared contract in `SKILL.md` (canonical 21-keypoint layout, crop convention, head signature).
This is the Python analog of `cpp-coding-standards.md`.

## Toolchain and Standard

| Setting | Value |
|:--|:--|
| **Language** | Python 3.10+ |
| **Future import** | `from __future__ import annotations` at the top of every module |
| **Type hints** | Mandatory on every public function/method — all params **and** the return |
| **Formatter** | `ruff format` (black-compatible; line length 100) |
| **Linter** | `ruff check` with `E,F,W,I,N,UP,B,SIM,RUF` enabled; **zero warnings** |
| **Type checker** | `mypy --strict` (or `pyright` strict) must be clean |
| **Indentation** | 4 spaces, never tabs (PEP 8) |
| **Imports** | stdlib / third-party / local groups, sorted by `ruff` (isort); no `import *` |

Tensor-heavy code is still fully typed: use `torch.Tensor`, `from torch import nn`, and precise
container types (`dict[str, Tensor]`, `Sequence[int]`) — never bare `Any` to dodge the checker.

## Naming Conventions

| Category | Style | Examples |
|:--|:--|:--|
| Modules / files | `snake_case.py` | `hot3d_dataset.py`, `keypoint_head.py` |
| Classes | `PascalCase` | `CnnEstimator`, `KeypointHead`, `TrainConfig` |
| Functions / methods / vars | `snake_case` | `forward()`, `set_seed()`, `crop_size` |
| "Private" members / helpers | `_leading_underscore` | `_build_backbone()`, `self._stride` |
| Constants | `UPPER_SNAKE` | `NUM_KEYPOINTS`, `DEFAULT_SEED` |
| Type variables | `TPascalCase` or `T` | `TConfig`, `T` |
| Enum members | `PascalCase` | `Split.Train`, `PoseDim.Two` |

Name tensors by **meaning, not shape or step index** — `keypoints`, not `out2`.

### Variable Naming Clarity

| Bad | Good | Why |
|:--|:--|:--|
| `x` | `crop` | What does the tensor hold? |
| `kp` | `keypoints` | Spell out the model output |
| `n` | `num_frames` | Count of what? |
| `h` | `hidden_state` | GRU/Transformer state, not height |
| `out2` | `coords_2d` | Meaning survives refactors; positions don't |
| `f()` | `compute_pck()` | Spell out the metric |

Acceptable short names: `i`, `j` (loop indices), `b` (batch loop index), `t` (time/frame index),
`lr` (learning rate, established term).

## Tensor Shape Discipline

Every `nn.Module.forward` MUST document input → output shapes in a one-line comment **and** the
docstring. Use `B` (batch), `T` (clip frames), `C/H/W` (image), `K` (keypoints = `NUM_KEYPOINTS`),
`D` (coord dim, 2 or 3).

```python
def forward(self, crop: Tensor) -> Tensor:
    # crop: [B, C, H, W] -> keypoints: [B, K, D]
    """Regress 2D/3D hand keypoints from a single right-hand crop."""
    features = self.backbone(crop)
    keypoints = self.head(features)
    return keypoints
```

Assert critical shapes at module boundaries (entry of `forward`, dataset `__getitem__` outputs);
prefer `einops.rearrange("b t k d -> b (t k) d")` over bare `.view()`/`.permute()` so the axes are
self-documenting. No silent broadcasting — make rank/shape explicit before arithmetic.

| Bad | Good |
|:--|:--|
| `x = x.view(x.size(0), -1, 3)` | `coords = rearrange(flat, "b (k d) -> b k d", d=cfg.pose_dim)` |
| (no shape doc) | `# x: [B, T, C, H, W] -> [B, T, K, D]` on `forward` |

## No Magic Numbers

Bare numeric literals (except `0`, `1`, loop bounds) are banned in model/data code. Every dim and
hyperparameter comes from a frozen `Config` dataclass populated from `configs/*.yaml`. The
**canonical keypoint count (21)** and the **input crop size** live in config and `SKILL.md` — never
re-typed inline.

| Bad | Good |
|:--|:--|
| `nn.Linear(512, 42)` | `nn.Linear(cfg.feat_dim, cfg.num_keypoints * cfg.pose_dim)` |
| `F.interpolate(x, size=224)` | `F.interpolate(x, size=cfg.crop_size)` |
| `clip[:150]` | `clip[: cfg.clip_len]` |

## Config and Reproducibility

```python
@dataclass(frozen=True)
class ModelConfig:
    num_keypoints: int = 21      # matches SKILL.md canonical layout
    pose_dim: int = 2            # 2D default; 3 enables 3D regression
    crop_size: int = 224
    feat_dim: int = 512

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

- Configs are `@dataclass(frozen=True)` (or pydantic) loaded from `configs/*.yaml` — never mutated.
- `set_seed(cfg.seed)` is called **once**, at the start of the entrypoint.
- `device` and AMP come from config; never hardcode `.cuda()` — always `.to(device)`.

## Structure and Scalability

- Small, single-responsibility modules; functions under ~40 lines.
- `nn.Module`s are **pure**: no file/network I/O, no logging side effects, nothing at import time.
- Models register in a **factory keyed by name** so `handgesture-train` selects by string:

```python
MODEL_REGISTRY: dict[str, type[BaseEstimator]] = {}

def register_model(name: str) -> Callable[[type[BaseEstimator]], type[BaseEstimator]]:
    def deco(cls: type[BaseEstimator]) -> type[BaseEstimator]:
        MODEL_REGISTRY[name] = cls
        return cls
    return deco

def build_model(name: str, cfg: ModelConfig) -> BaseEstimator:
    return MODEL_REGISTRY[name](cfg)
```

- Every runnable file ends with an `if __name__ == "__main__":` guard.
- Inject the `Config` (dependency injection); no global mutable state shared across modules.

## Logging and Errors

```python
import logging
logger = logging.getLogger(__name__)   # module level — never `print`
```

- Use `logging`, not `print`. Configure handlers only in the entrypoint, never in library modules.
- Raise **specific** exceptions with context: `raise FileNotFoundError(f"VRS missing: {path}")`.
- Validate config at construction and **fail fast** — bad `pose_dim`, missing crop size, etc.
- Never swallow errors with bare `except:`.

## PyTorch Idioms

- Wrap eval/inference in `torch.inference_mode()` (or `torch.no_grad()`); set `model.eval()` for
  validation and `model.train()` for training — explicitly, every loop.
- AMP via `torch.cuda.amp.autocast()` + `GradScaler`, both gated on `cfg.amp`.
- Avoid `.item()` / `.cpu()` / `.numpy()` inside hot loops — accumulate on-device, sync once.
- `DataLoader(num_workers=cfg.num_workers, pin_memory=True)`; `Dataset.__getitem__` is deterministic
  (seed-driven augmentation only).
- **ONNX-export-safe ops only** in `forward`: no data-dependent Python `if`/`for` over tensor
  values, no `.item()`, no python-`float`/numpy math in the graph. Use static shapes, mark dynamic
  axes explicitly in `torch.onnx.export`, and keep all math in `torch` ops.

## Banned Patterns (Full Table)

| Pattern | Use Instead |
|:--|:--|
| `print(...)` | module `logger` from `logging` |
| `except:` / `except Exception:` (broad) | specific exception types with context |
| Mutable default arg (`def f(x=[])`) | default `None`, build inside the body |
| `from module import *` | explicit named imports |
| Magic-number literal in model/data code | a field on the frozen `Config` |
| `.cuda()` hardcoded | `.to(device)` with `device` from config |
| Path built by string concat (`dir + "/" + f`) | `pathlib.Path(dir) / f` |
| Global mutable state / module-level singletons | inject `Config` / pass dependencies |
| Untyped public function | full param + return type hints |
| `assert` for runtime validation in library code | explicit `raise ValueError(...)` |
| numpy/python-float math inside `forward` (breaks ONNX) | `torch` tensor ops |
| `model(x)` without `.eval()` in validation | `model.eval()` + `torch.inference_mode()` |
| Re-defining the 21-keypoint layout or crop size | reference `SKILL.md` / `Config` |
| `tensor.view(...)` for non-trivial reshapes | `einops.rearrange(...)` |
