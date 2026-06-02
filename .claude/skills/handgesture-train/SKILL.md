---
name: handgesture-train
description: Use when generating the Python training code for the hand models — the CNN/GRU/Transformer hand-pose estimators (HOT3D VRS loader + real-hand FreiHAND/Ultralytics cache) and the static (HaGRID) + dynamic (Jester/synthetic motion) gesture classifiers — with model definitions, training loops, metrics, and ONNX export. Owns the model-architecture, HOT3D hand-segmentation, and Python coding-standards reference docs. Fans out generation across parallel subagents.
trigger: /handgesture-train
---

# handgesture-train

## Overview

A **codegen** skill: it generates the PyTorch training code for the hand models on HOT3D and
real-hand datasets. The core three estimators (CNN, GRU, Transformer) **regress right-hand
keypoints** — HOT3D has no gesture labels, so the *pose* path is regression, not classification.
On top of that this skill now also owns the **gesture classifiers**, which DO classify:
a **static** per-frame gesture CNN (HaGRID) and a **dynamic** (temporal keypoint-sequence) motion
recognizer (Jester / synthetic), plus the **HOT3D AVP-style interaction pseudo-labeler** for
sequence/frame labels such as tap, double tap, pinch-hold, pinch-drag, zoom, and rotate. It does
not contain the source — it is a recipe (files, signatures, the shared contract, the ONNX-export
command).

**REQUIRED BACKGROUND:** Use `superpowers:dispatching-parallel-agents` for the fan-out.
Run `handgesture-setup` first. The inference side that consumes the exported model is `handgesture-infer`.

**Bundled reference docs (hand to subagents verbatim):**
- **[model-architectures.md](model-architectures.md)** — CNN / GRU / Transformer design, the
  shared `KeypointHead` + `BaseEstimator`, losses (MSE / wing), metrics (PCK / MPJPE), ONNX
  export. Hand to the model subagents.
- **[hot3d-hand-segmentation.md](hot3d-hand-segmentation.md)** — extracting *only the hand* from
  HOT3D (the two reader stacks, MANO / UmeTrack, both cropping pipelines). Hand to the loader subagent.
- **[python-coding-standards.md](python-coding-standards.md)** — the PyTorch quality bar. Hand to
  **every** Python subagent (this is also the Python standard `handgesture-infer` references).
- **[python-testing-standards.md](python-testing-standards.md)** — the pytest + `pytest-benchmark`
  bar (test layout, markers, the e2e tests against the pinned APIs, the ONNX round-trip parity
  test, the inference benchmark). Hand to **every** Python subagent **and** to the test subagent
  (this is also the Python testing standard `handgesture-infer` references).

## When to Use

- Generating or regenerating the training pipeline (`src/data/`, `src/models/`, `train.py`,
  `export_onnx.py`).
- Adding/altering one of the three pose model styles.
- Training the **real-hand pose** model (cache + `cnn_realhands.yaml`), the **static gesture**
  classifier (`train_gesture.py`), or the **dynamic gesture** recognizer
  (`train_dynamic_gesture.py`). See the dedicated sections below.
- Generating or refreshing **Apple-Vision-Pro-style HOT3D interaction pseudo-labels** with
  `src/label_hot3d_interactions.py` before training a temporal interaction model.

Not for running the live demo (`handgesture-infer` / `handgesture-orchestrate`) or env setup.

## Shared contract (hand to EVERY subagent verbatim)

- **Output representation (first config decision):** default **2D keypoints** — 21 points
  per hand, regression. `3D keypoints` selectable via config. MANO-parameter regression is
  **out of scope**. The choice fixes the model head, loss (MSE / wing loss), and eval metric
  (PCK for 2D, MPJPE for 3D).
- **Canonical crop convention:** defined authoritatively in **`handgesture-infer`** (square crop
  around the right-hand bbox, fixed padding ratio, fixed input size, consistent centering/
  rotation). Training crops come from projecting HOT3D **GT (MANO/UmeTrack)** poses to 2D (see
  `hot3d-hand-segmentation.md`); they MUST match that convention so train and inference share one
  input distribution.
- **Data source:** HOT3D **`v4.0.0` full dataset** — downloaded from the
  `data/*_download_urls.json` manifests via the `hot3d` repo downloader (see `handgesture-setup`),
  extracted under `data/hot3d/<Hot3DAria|Hot3DQuest>/<P####_hash>/`. Read VRS +
  `hand_data/*.jsonl` via `projectaria_tools==1.5.1` + the `hot3d` `data_loaders/`.
  The `hand_data/*.jsonl` hold **pose parameters**; the 21 landmarks are computed at load time
  (`get_hand_landmarks`). Slice into 150-frame clips. **Participant-wise** train/val split —
  use `participant_id` from each sequence's `ground_truth/metadata.json` (no subject leakage).
  Color webcam-analog models train on the **Aria subset** (`214-1` RGB); Quest is mono-only.
  See **[hot3d-hand-segmentation.md](hot3d-hand-segmentation.md)** for the verified on-disk layout.
- **Layout:** `src/data/hot3d_dataset.py`, `src/models/{cnn,gru,transformer}.py`,
  `src/train.py`, `src/export_onnx.py`, `configs/{cnn,gru,transformer}.yaml`,
  checkpoints to `checkpoints/<model>/` (`.pt` + exported `.onnx`).
- **Model shapes:** CNN = single frame → keypoints. GRU & Transformer = 150-frame clip →
  per-frame keypoints (temporal coherence). All three share the keypoint head signature.

### Canonical 21-keypoint layout (the single definition — `handgesture-infer` references this)

MediaPipe-Hands ordering (HOT3D MANO/UmeTrack landmarks are remapped into this order during
dataset extraction; the web overlay in `handgesture-infer` uses the same order):

```
0  WRIST
1  THUMB_CMC    2  THUMB_MCP    3  THUMB_IP     4  THUMB_TIP
5  INDEX_MCP    6  INDEX_PIP    7  INDEX_DIP    8  INDEX_TIP
9  MIDDLE_MCP  10  MIDDLE_PIP  11  MIDDLE_DIP  12  MIDDLE_TIP
13 RING_MCP    14  RING_PIP    15  RING_DIP    16  RING_TIP
17 PINKY_MCP   18  PINKY_PIP   19  PINKY_DIP   20  PINKY_TIP
```

Skeleton edges (overlay + optional bone-length loss): wrist→{1,5,9,13,17}; each finger chain
`MCP→PIP→DIP→TIP` (thumb `CMC→MCP→IP→TIP`). Head output dim = `21 * (2 or 3)`. Do not redefine
this layout elsewhere.

## Generation procedure (fan-out)

1. **Generate shared config + keypoint-spec FIRST** (sequential dependency): the keypoint-spec
   config encoding the **canonical 21-point layout above**, crop config, and the `configs/*.yaml`
   schema. Everything below imports these.
2. **Dispatch parallel subagents — one per file**, each handed the shared contract above:
   - `src/data/hot3d_dataset.py` — **heaviest unit.** Follow the VRS loader (§4) in
     `hot3d-hand-segmentation.md`: load VRS via `projectaria_tools` + `hot3d` `data_loaders/`
     over the extracted `data/hot3d/.../<P####_hash>/` tree, compute GT landmarks via
     `get_hand_landmarks` (UmeTrack preferred), select the right hand and camera (`214-1` for
     the color/Aria model), project → 2D, derive the right-hand crop per the canonical
     convention, emit `(crop_or_clip, keypoints)`, participant-wise split on
     `metadata.json:participant_id`.
   - `src/models/cnn.py` — single-frame conv backbone + keypoint head.
   - `src/models/gru.py` — per-frame feature extractor + GRU over the clip + keypoint head.
   - `src/models/transformer.py` — per-frame features + temporal transformer + keypoint head.
   - `src/train.py` — AMP, per-model config, PCK/MPJPE metrics, checkpointing.
   - `src/export_onnx.py` — load `.pt`, export `.onnx` with named dynamic axes for
     `handgesture-infer`'s ONNX Runtime session.
   - `tests/` — the **test subagent** (also handed `python-testing-standards.md`): pytest covering
     the dataset tuple/shape + disjoint participant split, `build_model`/`MODEL_REGISTRY` forward &
     backward, the `train.py` step + checkpoint, the **ONNX export round-trip parity** test, and
     the inference benchmark. It targets the **pinned shared contract** above (paths, the
     `(crop, keypoints)` tuple, `[*, 21, D]`), so it runs in this parallel wave — it must not name
     symbols the impl subagents don't emit.
3. **Integrate & smoke-test** after subagents return: run `pytest -m "not dataset"` — confirm one
   forward/backward step per model on a tiny batch and the `export_onnx.py` ONNX round-trip parity
   test pass (a loadable `.onnx` matching the torch model within `atol`).

## Real-hand pose training (recommended for the live webcam demo)

HOT3D is head-mounted (egocentric→webcam gap), so the live demo's pose model is trained on **real
desktop-hand** crops via a decode-once cache:

1. **Build a cache** with `src/data/cache_dataset.py` — `--source {hot3d,freihand,ultralytics,combined}`
   (default `hot3d`). `combined` mixes FreiHAND + Ultralytics human hands. Cache each split:
   ```bash
   python -m src.data.cache_dataset --source combined --split train --out-dir cache/realhands
   python -m src.data.cache_dataset --source combined --split val   --out-dir cache/realhands
   ```
2. **Train the CNN** from the cache with the pretrained-backbone config
   `configs/cnn_realhands.yaml` (ImageNet **MobileNetV3-Large** backbone, fine-tuning schedule):
   ```bash
   python -m src.train --model cnn --config configs/cnn_realhands.yaml --cache-dir cache/realhands
   ```
   `--cache-dir` reads `<cache-dir>/{train,val}` (fork-safe, allows `num_workers>0`) instead of the
   VRS loader. The checkpoint goes to the config's `checkpoint_dir`; export with `export_onnx.py`.
   The live worker / supervisor load the pose model at `checkpoints_rh/cnn/model.onnx` (the
   supervisor default), so place/export the trained model there.

**VRAM-safety:** `src/cuda_memory.py` caps the process (`mem_get_info` + `set_per_process_memory_fraction`)
and provides OOM-safe automatic batch-size backoff, used across the training entrypoints.

## Static gesture training (HaGRID — `src/train_gesture.py`)

Trains the `gesture_cnn` classifier over the **19 `GESTURE_CLASSES`** (HaGRID) — single crop
`[B,C,S,S]` → `gesture_logits [B,19]` (the static gesture the live worker reads via `--gesture-onnx`):

```bash
python -m src.train_gesture \
    --annotations-dir data/hagrid/hagrid-sample-500k-384p/ann_train_val \
    --images-dir data/hagrid/hagrid-sample-500k-384p/hagrid_500k \
    --device cuda   # -> checkpoints/gesture_cnn/model.pt ; export to model.onnx
```

HaGRID is **static image data**. Use it for hand detection, static gesture classification, and
visual-feature pretraining. Do **not** use HaGRID as the primary source for tap, double tap,
pinch-hold, pinch-drag, zoom, or rotate labels; those need temporal hand-pose trajectories.

## HOT3D AVP-style interaction pseudo-labeling

HOT3D is the correct in-repo source for Apple-Vision-Pro-style **sequence/frame labeling** because
it has ordered hand-pose trajectories. It does **not** contain ground-truth AVP interaction labels,
so labels are deterministic pseudo-labels generated from geometry and timing, then manually
reviewed if they will be used as training truth.

Use `src/label_hot3d_interactions.py` to read HOT3D VRS sequences and emit one label row per frame:

```bash
python -m src.label_hot3d_interactions \
    --data-root data/hot3d \
    --out data/hot3d_avp_interaction_labels.jsonl \
    --format jsonl \
    --frame-stride 1
```

For a quick smoke run:

```bash
python -m src.label_hot3d_interactions \
    --data-root data/hot3d \
    --out data/hot3d_avp_interaction_labels_smoke.jsonl \
    --max-frames 200
```

The output schema is:

```text
sequence_id,timestamp_ns,frame_index,
left_label,left_value,right_label,right_value,two_hand_label,two_hand_value
```

The label space is `INTERACTION_CLASSES` from `src/contracts.py`:

```text
none
tap
double_tap
hold
drag
two_hand_zoom_in
two_hand_zoom_out
two_hand_rotate_cw
two_hand_rotate_ccw
two_hand_pan
```

Labeling rules:

- **Pinch gate:** thumb-tip to index-tip distance in crop-relative keypoints. With HOT3D depth
  enabled, the gate is 3D: `sqrt(dx^2 + dy^2 + (z_scale * dz)^2)`.
- **Tap:** pinch closes then opens within `--click-max-frames`.
- **Double tap:** two tap releases within `--double-tap-frames`.
- **Hold:** pinch remains closed beyond `--hold-frames` with no drag.
- **Drag:** pinch remains closed while the thumb-index midpoint moves through full-frame pixels.
- **Zoom:** both hands are pinching and inter-hand pinch-point distance increases/decreases.
- **Rotate:** both hands are pinching and the left-to-right pinch-point angle changes.

Important accuracy constraints:

- Use **full-frame pinch-point coordinates** for drag, zoom, rotate, and pan. Crop-relative
  keypoints hide global hand motion because the crop follows the hand.
- Use **both HOT3D hands** for zoom and rotate. Right-hand-only pose samples can label tap/hold/drag
  but cannot label two-hand interactions.
- Treat generated labels as **pseudo-labels**, not human ground truth. Review/correct high-value
  spans before final supervised training.
- Keep participant-wise splits. Do not randomly split labeled clips across frames because adjacent
  HOT3D frames are highly correlated.

Implementation files:

- `src/data/hot3d_interaction_labels.py` — pure frame-sequence labeler, JSONL/CSV writers, and
  HOT3D two-hand frame extractor.
- `src/label_hot3d_interactions.py` — CLI wrapper.
- `tests/test_hot3d_interaction_labels.py` — hermetic tests for tap, drag, sequence reset, and
  two-hand zoom labeling.

## Dynamic gesture training (motion — `src/train_dynamic_gesture.py`)

Trains a temporal **keypoint-sequence** model (`src/models/dynamic_gesture.py`: `dynamic_gru` /
`dynamic_transformer` — clip `[B,T,42]` → one class `[B,8]`) over the 8 `DYNAMIC_GESTURE_CLASSES`
(`idle,zoom_in,zoom_out,click,swipe_left,swipe_right,swipe_up,swipe_down`). Data source is chosen at
runtime:

- **Jester** (real): run `src/extract_jester_keypoints.py` over a manual Qualcomm/Jester download
  (`data/jester`) — MediaPipe per frame → `[T,42]` `.npy` + `manifest.json`
  (`JesterKeypointDataset`). Then point `--jester-dir` at it.
- **Synthetic bootstrap** (no download): when `--jester-dir` is empty/absent, training falls back to
  `SyntheticDynamicGestureDataset`.

```bash
python -m src.extract_jester_keypoints --jester-root data/jester --out-dir data/jester_keypoints
python -m src.train_dynamic_gesture --model dynamic_transformer --device cuda \
    --jester-dir data/jester_keypoints   # omit --jester-dir for the synthetic bootstrap
# -> checkpoints/dynamic_transformer/model.pt ; export to model.onnx (input keypoint_clip [B,T,42])
```

`export_onnx.py`'s dynamic branch (`--model dynamic_gru|dynamic_transformer`) emits the
`keypoint_clip` → `dynamic_gesture_logits` graph the live worker loads via `--dynamic-onnx`.

## Testing & Benchmarks

The test subagent emits a **pytest** suite to **[python-testing-standards.md](python-testing-standards.md)**
under `tests/`, exercising the real APIs end-to-end:

- **Dataset** (`src/data/hot3d_dataset.py`): `__getitem__` returns the `(crop_or_clip, keypoints)`
  tuple with the contract shapes (`K=21`); the participant-wise split is **disjoint** (no subject
  leakage). `@pytest.mark.dataset`, with a synthetic fallback for the shape contract.
- **Models** (`build_model(name, cfg)` + `MODEL_REGISTRY`): forward → `[B,K,D]`/`[B,T,K,D]`; one
  backward step gives finite grads.
- **Train** (`src/train.py`): one step on a 2-sample synthetic loader writes a reloadable checkpoint.
- **ONNX export round-trip** (`src/export_onnx.py`): export → `onnxruntime.InferenceSession` → assert
  `[*, 21, D]`, named dynamic axes, and **parity** with the torch model within `atol` — the contract
  bridge to `handgesture-infer`.
- **Inference benchmark** (`tests/benchmark/test_infer_bench.py`, `@pytest.mark.benchmark`): median/p95
  latency (ms) + FPS for torch and onnxruntime, reported to JSON; asserts `median_ms <= cfg.max_latency_ms`
  (loose default). *Sanity check — the canonical inference benchmark lives in `handgesture-infer`.*

A **shared dummy `.onnx`** fixture (a freshly-built, **untrained** model exported via
`export_onnx.py`) implements `[*, 21, D]` with named dynamic axes; `handgesture-infer`'s C++
GoogleTest suite validates the same fixture, keeping both sides agreed on the ONNX contract.

Run: fast CI `pytest -m "not dataset and not benchmark"` · benchmark `pytest -m benchmark --benchmark-json=bench.json`.

**Pose-accuracy bake-off harness.** Honest pose accuracy is the **held-out FreiHAND evaluation set**
(`src/benchmark/freihand_eval.py`, `FreiHandEvalBenchmark`) scored through the provider abstraction
`src/benchmark/pose_provider.py` (`PoseProvider` Protocol + `bench_provider`). To **add/benchmark a
provider**, implement an object with `name` + `predict(sample) -> [21, 2]` (optionally `predict_xyz`
for depth) and pass it to `bench_provider(...)` over `FreiHandEvalBenchmark.samples()` — it emits
PCK@thresholds / MPJPE / FPS to JSON on the SAME samples as the trained estimators. The bake-off
(`validation/POSE_BAKEOFF.md`) reports cnn_realhands and MediaPipe; cnn_realhands' true held-out
PCK@0.2 is 0.95 (earlier 0.99 was on training images).

## Common Mistakes

- **Crop convention drift** between training (GT-MANO) and inference (MediaPipe) → train/test
  distribution mismatch. Both MUST share the convention.
- **Subject leakage** from a random split instead of participant-wise.
- **Egocentric→webcam gap:** HOT3D is head-mounted; a desktop webcam differs in viewpoint —
  expect reduced live accuracy. Document it; do not silently assume parity.
- **ONNX export without dynamic axes** → C++ session can't handle the runtime batch/seq.
- Subagents inventing their own paths/keypoint layout because they weren't handed the contract.
- **Tests naming symbols the impl didn't emit** → the suite silently misses the code. Tests target
  the pinned contract only: paths, `build_model`/`MODEL_REGISTRY`, the `(crop, keypoints)` tuple,
  `[*, 21, D]`.
- **No tests / no benchmark** generated → ship the `tests/` subagent every run; an inference
  benchmark (latency/FPS) is required, not optional.
