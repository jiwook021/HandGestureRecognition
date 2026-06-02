# Python Testing Standards — HOT3D Hand-Pose

The single **Python testing standard** for the repo. Every Python codegen skill produces tests to
this bar: `handgesture-train` (models, data, train, export) and `handgesture-infer`'s Python units
(capture, localizer, `infer_server.py`, the WebSocket bridge) and `handgesture-orchestrate`'s
pipeline test all reference this file — the Python analog of `cpp-testing-standards.md`. Hand it
verbatim to every Python **test** subagent. It complements — never overrides —
`python-coding-standards.md` and the `SKILL.md` shared contract (canonical 21-keypoint layout,
crop convention, head signature, `(crop, keypoints)` tuple, ONNX `[*, 21, D]` output).

## Toolchain and Standard

| Setting | Value |
|:--|:--|
| **Framework** | `pytest` (unit + integration) |
| **Benchmark** | `pytest-benchmark` (inference latency / throughput) |
| **Install** | `pip install pytest pytest-benchmark` |
| **Layout** | `tests/` mirroring `src/` (`tests/test_<module>.py`), fixtures in `tests/conftest.py`, benchmarks in `tests/benchmark/` |
| **Test files** | `test_*.py`; test functions `test_*`; one behavior per test |
| **Quality bar** | Tests follow `python-coding-standards.md` — fully type-hinted, `ruff`/`mypy` clean, no `print` |

`handgesture-setup` **may** mirror the install line above, but the suite is self-contained and does
not require any change to that skill to run.

## Markers (registered in `pyproject.toml`/`pytest.ini`)

| Marker | Meaning |
|:--|:--|
| `@pytest.mark.dataset` | Needs the HOT3D dataset on disk — **skip** (don't fail) when `data/hot3d/` is absent |
| `@pytest.mark.gpu` | Needs CUDA — skip when `torch.cuda.is_available()` is `False` |
| `@pytest.mark.benchmark` | Inference benchmark — excluded from the fast CI run |

- **Fast CI:** `pytest -m "not dataset and not benchmark"` — runs purely on synthetic tensors, no
  dataset, no GPU required.
- **Full:** `pytest` · **Benchmarks only:** `pytest -m benchmark --benchmark-json=bench.json`.

## Determinism and Fixtures

- Call the existing `set_seed(cfg.seed)` (see `python-coding-standards.md` §Config) inside fixtures
  so every test is reproducible.
- Unit tests build **tiny synthetic tensors** from a frozen test `ModelConfig` (small `crop_size`,
  `clip_len`, `feat_dim`) — **never** a real training run or a real dataset read.
- Shared fixtures in `conftest.py`: `cfg` (test config), `synthetic_crop` (`[C,H,W]`),
  `synthetic_clip` (`[T,C,H,W]`), `synthetic_batch`, and `dummy_onnx_path` (see below).

### Shared dummy-ONNX fixture (train ↔ infer contract bridge)

`dummy_onnx_path` **generates a tiny dummy `.onnx`** (NOT a trained model) that implements the
export contract: a single input and a `[*, 21, D]` output with **named dynamic axes** (`batch`,
and `seq` for temporal models). It is produced by exporting a freshly-built (untrained) model via
`src/export_onnx.py`'s export function — so the *same code path* under test produces the fixture.
`handgesture-infer`'s C++ GoogleTest suite validates this **same** contract (`[*, 21, D]`, dynamic
axes, node names), keeping both suites agreed on the ONNX bridge.

## End-to-End Tests — target the pinned API surface only

Tests target **only** paths and data contracts the `SKILL.md` pins. Do **not** invent class/method
names; if a needed symbol isn't pinned, it must be added to the SKILL contract first.

### `tests/test_dataset.py` — `src/data/hot3d_dataset.py`
- `__getitem__` returns the pinned `(crop_or_clip, keypoints)` tuple. Shapes: single-frame
  `crop=[C,H,W]`, `keypoints=[K,D]`; temporal `clip=[T,C,H,W]`, `keypoints=[T,K,D]`, with
  `K == NUM_KEYPOINTS == 21` and `D ∈ {2,3}` from config. `@pytest.mark.dataset`.
- **Participant-wise split has no subject leakage:** the train and val `participant_id` sets are
  **disjoint** (assert empty intersection). `@pytest.mark.dataset`.
- **Synthetic fallback** (no marker): a fake sample source exercises the same shape/tuple contract
  so the dataset's output API is covered even when `data/hot3d/` is absent.

### `tests/test_models.py` — `build_model(name, cfg)` + `MODEL_REGISTRY`
- For **every** name in `MODEL_REGISTRY`: `build_model(name, cfg)` returns a `BaseEstimator`;
  `forward` on `synthetic_batch` yields `[B,K,D]` (CNN) or `[B,T,K,D]` (GRU/Transformer).
- One backward step: loss is finite, `.backward()` populates finite grads on all trainable params.
- ONNX-export safety smoke: `forward` runs under `torch.inference_mode()` without Python-side
  data-dependent control flow errors.

### `tests/test_train.py` — `src/train.py`
- One optimizer step on a **2-sample synthetic loader** runs end-to-end (build → forward → loss →
  backward → step) and **writes a checkpoint** to a `tmp_path`; reloading it restores weights.

### `tests/test_export_onnx.py` — `src/export_onnx.py` (the contract bridge)
- Export a built model → load with `onnxruntime.InferenceSession(dummy_onnx_path)` → run on a
  random input of the contract shape.
- Assert: output shape is `[*, 21, D]`; the expected **named dynamic axes** are present on the
  input/output; and **parity** — ONNX outputs match the eval-mode torch model within `atol`
  (e.g. `1e-4`). This is the test `handgesture-infer` relies on for the ONNX it consumes.

## Inference Benchmark — `tests/benchmark/test_infer_bench.py`

A **sanity-check** benchmark on the exported model (the *canonical* inference benchmark lives in
`handgesture-infer`). `@pytest.mark.benchmark`.

- Times **(a)** `model.eval()` + `torch.inference_mode()` torch inference and **(b)** the
  `onnxruntime.InferenceSession.run` on a fixed-size input.
- Protocol: `warmup` iterations (discarded) then `measure` iterations; report **median** and
  **p95** latency (ms) and **throughput (FPS)**; write a JSON report
  (`--benchmark-json=` or a manual dump).
- **Threshold (report + configurable budget):** assert `median_ms <= cfg.max_latency_ms`, where
  `max_latency_ms` is a **loose default** on the config (generous enough not to flake on slow CI)
  and the benchmark is excluded from the fast CI run. It measures and reports first; the assertion
  is a guardrail, not a tight SLA.

## Banned in tests

| Pattern | Use instead |
|:--|:--|
| Network / real-dataset reads in a unit test | synthetic tensors; gate real data behind `@pytest.mark.dataset` |
| A real (slow) training run to test a step | one step on a 2-sample synthetic loader |
| Hard latency thresholds that flake | report median/p95 + assert against `cfg.max_latency_ms` (loose) |
| Naming a symbol the impl doesn't emit | target pinned paths/contracts (`build_model`, the tuple, `[*,21,D]`) |
| `assert` on floats without tolerance | `torch.allclose` / `np.allclose` with explicit `atol` |
| Untyped test helpers | full type hints (same bar as `src/`) |
