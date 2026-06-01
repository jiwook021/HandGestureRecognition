# HOT3D Hand Gesture Recognition — End-to-End

Train PyTorch hand-pose models on the **HOT3D** dataset, export them to **ONNX**, and run **live
webcam inference** whose 21-keypoint hand skeleton is streamed to a browser overlay.

```
 webcam ──► capture ──ZMQ:5555──► localizer ──ZMQ:5557──► pose worker ──WS:8765──► browser
          (GStreamer)         (MediaPipe Tasks)        (ONNX Runtime,         (canvas
                              right-hand crop          sliding window for      skeleton
                                                       GRU temporal)           overlay)
                                  ▲ orchestrator control plane ZMQ:5556 (REQ/REP, heartbeats) ▲
```

Training is **PyTorch**; the live pose worker runs the exported **ONNX** graph via ONNX Runtime
(CUDA EP, CPU fallback). All cross-process contracts live in one place: [`src/contracts.py`](src/contracts.py).

## Models

| Model | File | Task | Quality |
|-------|------|------|---------|
| Real-hand pose CNN | `checkpoints_rh/cnn/model.onnx` | 21-keypoint hand pose (FreiHAND-style real hands) | **PCK@0.2 = 0.95 / PCK@0.05 = 0.56** on the held-out FreiHAND eval set (the earlier 0.99 was on training images) |
| (old) egocentric pose CNN | `checkpoints/cnn/model.onnx` | HOT3D head-mounted pose | PCK@0.2 ≈ 0.41 (domain-mismatched on webcams) |
| HaGRID gesture | `checkpoints/gesture_cnn/model.onnx` | 19-class static gesture | ~90% top-1 |

Use **`checkpoints_rh/cnn/model.onnx`** for anything with a real (webcam/photo) hand — it is far more
accurate than the egocentric `checkpoints/cnn` model, which was trained on head-mounted HOT3D frames.
Pair it with `checkpoints/gesture_cnn/model.onnx` to also classify the gesture.

### Pose accuracy / model bake-off

A bake-off on the **held-out FreiHAND evaluation set** (`validation/POSE_BAKEOFF.md`) compared the
real-time pose providers. Our `cnn_realhands` wins on speed and stays the default:

| Provider | PCK@0.05 | MPJPE ↓ | FPS | Notes |
|----------|---------|---------|-----|-------|
| cnn_realhands (default) | 0.56 | 0.066 | 290 | our MobileNetV3 (PCK@0.2 = 0.95 held-out) |
| MediaPipe HandLandmarker | 0.45 | 0.101 | 60 | ~20% miss on tight crops, not FreiHAND-tuned |

Select the provider at runtime with **`--pose-provider {cnn,mediapipe}`** (default `cnn`, fastest
and backward-compatible; `mediapipe` = its own landmarks) — available on the
supervisor, `infer_server`, and both demos. The honest harness is
`validation/POSE_BAKEOFF.md` / `src/benchmark/freihand_eval.py`.

The live worker also applies per-hand **One-Euro temporal smoothing** (reduces keypoint jitter ~68%;
`--no-smoothing` to disable on the supervisor / `infer_server`) and, when the provider supplies depth
(MediaPipe z), a **3D thumb-index pinch** metric (2D fallback otherwise).

## Layout

| Path | Purpose |
|------|---------|
| `src/contracts.py` | **Single source of truth** — IPC ports, 21-keypoint order + skeleton edges, `square_and_pad` crop convention, WebSocket schema, ONNX I/O names, control protocol |
| `src/models/{base,cnn,gru,transformer}.py` | `ModelConfig`, `KeypointHead`, `MODEL_REGISTRY`, shared `HandCropEncoder` backbone, and the 3 estimators |
| `src/data/hot3d_dataset.py` | HOT3D VRS loader (projectaria_tools) + a `SyntheticHot3dDataset` fallback for tests/CI |
| `src/train.py` | training loop — wing loss, PCK/MPJPE, checkpointing |
| `src/export_onnx.py` | PyTorch → ONNX (opset 17) + round-trip parity verify |
| `src/capture/gstreamer_capture.py` | webcam → JPEG → ZMQ PUB :5555 |
| `src/localize/hand_localizer.py` | MediaPipe right-hand crop → ZMQ PUB :5557 |
| `src/inference/infer_server.py` | ONNX pose worker + WebSocket server :8765 |
| `src/orchestrate/supervisor.py` | launches + supervises the 4 stages (control plane :5556) |
| `src/web/{index.html,app.js,constants.js}` | vanilla-JS wide full-frame skeleton overlay — both hands at real frame positions (Right cyan / Left orange) + gesture/interaction tiles |
| `tests/`, `tests/benchmark/` | pytest suite (synthetic, no data needed) + latency benchmark |

## Setup

The ML stack (PyTorch+CUDA, MediaPipe, ONNX Runtime, pyzmq, einops) is already installed. To
(re)install everything: `pip install -r requirements.txt`. Dev tools: `pip install ruff mypy pytest pytest-benchmark`.

The MediaPipe **Tasks** hand-landmarker model is at `models/hand_landmarker.task` (used by the localizer).

## Quick start (synthetic — no dataset, runs anywhere)

These exercise the exact same PyTorch training code as the real HOT3D runs below — CNN (single-frame)
and Transformer/GRU (temporal) — on synthetic data, so they need no dataset or GPU:

```bash
# Train each model on synthetic data → checkpoints/<model>/model.pt
python3 -m src.train --model cnn         --synthetic --epochs 1 --batch-size 8 --device cpu
python3 -m src.train --model gru         --synthetic --epochs 1 --batch-size 8 --device cpu
python3 -m src.train --model transformer --synthetic --epochs 1 --batch-size 8 --device cpu

# Export a checkpoint to ONNX (parity-verified against the torch model)
python3 -m src.export_onnx --model cnn --checkpoint checkpoints/cnn/model.pt --output checkpoints/cnn/model.onnx

# Tests + benchmark
python3 -m pytest -m "not dataset and not gpu and not benchmark" -q   # 102 fast tests
python3 -m pytest tests/benchmark -m benchmark -q                     # latency report
python3 -m ruff check src tests                                       # lint
```

## Real HOT3D training

**Download.** The HOT3D downloader takes data types by **integer index** (not name). For the loader
you need `main_vrs` (0), `mps_slam_calibration` (2), `ground_truth` (5), `hand_data` (6):

```bash
DL=third_party/hot3d/hot3d/data_downloader/dataset_downloader_base_main.py
# one sequence (~1.75 GB):
python3 $DL -c data/Hot3DAria_download_urls.json -o data/hot3d -l P0001_10a27bf7 -d 0 2 5 6
# all 198 Aria sequences (hundreds of GB, resumable — omit -l):
python3 $DL -c data/Hot3DAria_download_urls.json  -o data/hot3d -d 0 2 5 6
python3 $DL -c data/Hot3DQuest_download_urls.json -o data/hot3d -d 0 5 6   # Quest (mono)
```

**Build the decode-once cache (shared by every model).** The VRS loader decodes each frame on every
access (slow, GPU-starved). For thorough multi-epoch training, build a decode-once cache with frame
subsampling (`--frame-stride`; HOT3D Aria is ~30 fps so adjacent frames are near-duplicates), then
train from the cache with multiple fork-safe workers (~50× faster). The same `data/cache` feeds the
CNN, Transformer, and GRU:

```bash
python3 -m src.data.cache_dataset --data-root data/hot3d --out-dir data/cache --split train --frame-stride 5
python3 -m src.data.cache_dataset --data-root data/hot3d --out-dir data/cache --split val   --frame-stride 5
```

Training is **pure PyTorch** (`src/train.py`: wing loss, PCK/MPJPE metrics, AMP, cosine-LR schedule,
CUDA-OOM auto-batch-finder, checkpointing). Without `--cache-dir` training falls back to the direct VRS
loader (`num_workers=0`, slow). `--max-sequences N` caps sequences on either path; `--device cpu` runs
anywhere (no GPU). All hyperparameters come from the YAML `--config`; CLI flags override individual fields.

### CNN-based (single-frame pose)

A single RGB hand crop → `HandCropEncoder` (MobileNetV3-lite backbone, `feat_dim 256`) → shared
`KeypointHead` → `[B, 21, D]` keypoints (`src/models/cnn.py`). Config `configs/cnn.yaml`:
`crop_size 128`, `coord_dim 2`, `batch_size 64`, `lr 1e-3`, `epochs 80`, AMP, `num_workers 8`.

```bash
# train (PyTorch, GPU) → checkpoints/cnn/model.pt
python3 -m src.train --model cnn --config configs/cnn.yaml --cache-dir data/cache --device cuda --output-dir checkpoints
# export the trained PyTorch checkpoint → ONNX (parity-verified)
python3 -m src.export_onnx --model cnn --checkpoint checkpoints/cnn/model.pt --output checkpoints/cnn/model.onnx
```

### Transformer-based (temporal pose)

A clip of frames → the **same** per-frame `HandCropEncoder` → sinusoidal positional encoding →
`nn.TransformerEncoder` stack over the time axis → per-timestep `KeypointHead` → `[B, T, 21, D]`
(`src/models/transformer.py`). Config `configs/transformer.yaml`: `seq_len 150`, `d_model 256`,
`nhead 8`, `depth 4`, `ffn_dim 1024`, `dropout 0.1`, `batch_size 16`, `lr 3e-4`, `epochs 60`.
`causal_mask: true` applies an upper-triangular `-inf` attention mask so each timestep attends only to
current/past frames — training matches streaming inference (no future leakage). Cached clips are
assembled within a single sequence.

```bash
# train (PyTorch, GPU) → checkpoints/transformer/model.pt
python3 -m src.train --model transformer --config configs/transformer.yaml --cache-dir data/cache --device cuda --output-dir checkpoints
```

> **ONNX note (Transformer):** the Transformer trains end-to-end in PyTorch and yields a usable
> `.pt` checkpoint, but `src.export_onnx` currently **rejects** it: `nn.TransformerEncoder`'s
> attention bakes the clip length `inputs.shape[1]` into the graph, so the dynamic seq axis the
> parity check requires cannot hold (the check is intentionally strict; see `src/export_onnx.py`).
> Use the Transformer as the PyTorch-side temporal estimator / research model. For temporal models
> deployed live over **ONNX**, use the **GRU** below — it exports cleanly with a dynamic seq axis and
> is what the live temporal demo loads (`checkpoints/gru/model.onnx`).

### GRU-based (temporal pose, ONNX-deployable)

A causal `nn.GRU` over the per-frame `HandCropEncoder` features → per-frame keypoints (`src/models/gru.py`,
`configs/gru.yaml`: `seq_len 150`, `hidden_size 256`, `num_layers 2`, `bidirectional false`). Same
PyTorch train flow, and unlike the Transformer it exports to a dynamic-seq ONNX graph:

```bash
# train (PyTorch, GPU) → checkpoints/gru/model.pt
python3 -m src.train --model gru --config configs/gru.yaml --cache-dir data/cache --device cuda --output-dir checkpoints
# export → ONNX; --seq-len sizes the export dummy clip (the seq axis stays dynamic)
python3 -m src.export_onnx --model gru --checkpoint checkpoints/gru/model.pt --output checkpoints/gru/model.onnx --seq-len 150
```

> **Domain note:** HOT3D is egocentric (head-mounted) and your webcam is exocentric, so live pose
> *accuracy* will be rough. The system proves the full plumbing (train → ONNX → live → overlay), not
> pose fidelity. Aria sequences are RGB; Quest sequences are monochrome (the loader broadcasts mono to 3 channels).

## Retrain the production models (reference)

The shipped `checkpoints_rh/cnn` (real-hand pose, PCK@0.2 ≈ 0.99) and `checkpoints/gesture_cnn`
(HaGRID gesture, ~90% top-1) models were produced as follows. You normally do not need to retrain.

**Real-hand pose CNN** — build the decode-once cache from the combined real-hand datasets, then train
and export:

```bash
# 1. cache (per split) → data/cache_realhands
python3 -m src.data.cache_dataset --source combined --split train --out-dir data/cache_realhands
python3 -m src.data.cache_dataset --source combined --split val   --out-dir data/cache_realhands
# 2. train (GPU) → checkpoints_rh/cnn/model.pt
python3 -m src.train --model cnn --config configs/cnn_realhands.yaml \
    --cache-dir data/cache_realhands --device cuda --output-dir checkpoints_rh
# 3. export → checkpoints_rh/cnn/model.onnx
python3 -m src.export_onnx --model cnn \
    --checkpoint checkpoints_rh/cnn/model.pt --output checkpoints_rh/cnn/model.onnx
```

**HaGRID gesture classifier** — train the 19-class classifier and export to ONNX:

```bash
python3 -m src.train_gesture --backbone mobilenet_v3_large --epochs 5 --amp \
    --output checkpoints/gesture_cnn/model.pt
python3 -m src.export_onnx --model gesture_cnn \
    --checkpoint checkpoints/gesture_cnn/model.pt --output checkpoints/gesture_cnn/model.onnx
```

## Offline demo (no webcam — works in WSL)

The offline demos run the **exact same** localize → pose → gesture pipeline as the live worker, but on
a still image or a video file, so they need no camera and no ZeroMQ. Output is written to disk. Providers
default to **CPU**, which is plenty fast for these demos (~2.5 ms/inference) and avoids the in-process
CUDA-EP init failure that MediaPipe can trigger — so the default run is clean (no EP-error noise).
Pass `--device cuda` to opt into CUDA (with automatic CPU fallback).

**Single image** → annotated skeleton + gesture label:

```bash
python3 -m src.demo_image \
    --image <path.jpg> \
    --pose-onnx checkpoints_rh/cnn/model.onnx \
    --gesture-onnx checkpoints/gesture_cnn/model.onnx \
    --out demo_out.png
```

**Video** → annotated mp4 (skeleton drawn back onto the full frame each frame a hand is found):

```bash
python3 -m src.demo_video \
    --video <clip.mp4> \
    --pose-onnx checkpoints_rh/cnn/model.onnx \
    --gesture-onnx checkpoints/gesture_cnn/model.onnx \
    --out demo_out.mp4
```

Sample HaGRID images ship under `data/hagrid/hagrid-sample-500k-384p/hagrid_500k/train_val_<gesture>/`
(e.g. `train_val_peace`, `train_val_like`, `train_val_ok`), so you can try the image demo with no
download. `--gesture-onnx` is optional (drop it for pose-only); both demos accept `--device {auto,cpu,cuda}`
(default `auto` = CPU) and `--pose-provider {cnn,mediapipe}` (default `cnn`). With `mediapipe` the
demo `--pose-onnx` is unused.

## Live webcam demo (WSL)

WSL has no webcam by default — attach a USB camera from the **Windows host** first:

```powershell
# Windows PowerShell (admin):
usbipd list
usbipd attach --wsl --busid <BUSID>     # re-run after replug/reboot
```

Then in WSL confirm `/dev/video0` exists and bring up the pipeline (real-hand pose + live gesture label):

```bash
# all 4 stages + web page on http://localhost:8000
python3 -m src.orchestrate.supervisor \
    --onnx checkpoints_rh/cnn/model.onnx \
    --gesture-onnx checkpoints/gesture_cnn/model.onnx
```

For MediaPipe's own landmarks, add `--pose-provider mediapipe`. The default `cnn` is fastest.
Per-hand One-Euro smoothing is on by default — pass `--no-smoothing` to disable it. Both flags are
forwarded to the worker.

Open <http://localhost:8000> — a **wide, full-frame** canvas (frame aspect, fills the viewport width)
renders the live hand skeletons (skeletons only, no video) at their **real, separated** frame
positions (Right = cyan, Left = orange), plus status tiles for the current gesture and the
**Apple-Vision-Pro interactions**: per-hand `tap` / `double_tap` / `hold` / `drag` and a prominent
fused two-hand `zoom` / `rotate` / `pan`. The worker measures these in **frame space** (each crop
carries its source-frame crop box + frame size), which is also what lets the browser place each hand
at its true location.

**No webcam?** Run with a synthetic test pattern (the pipeline runs end-to-end without a camera):
`python3 -m src.orchestrate.supervisor --onnx checkpoints_rh/cnn/model.onnx --gesture-onnx checkpoints/gesture_cnn/model.onnx --test-source`.
Or run any stage standalone, e.g. `python3 -m src.capture.gstreamer_capture --test-source`.

A temporal pose model works the same way:
`python3 -m src.orchestrate.supervisor --onnx checkpoints/gru/model.onnx --temporal --seq-len 150 --coord-dim 2`.

## Contracts (ports & schema) — see `src/contracts.py`

| Endpoint | Bound by | Role |
|----------|----------|------|
| `tcp://127.0.0.1:5555` | capture | frames (PUB) |
| `tcp://127.0.0.1:5557` | localizer | right-hand crops (PUB) |
| `tcp://127.0.0.1:5556` | orchestrator | control/heartbeat (REP) |
| `ws://0.0.0.0:8765` | pose worker | keypoints (WebSocket) |
| `http://localhost:8000` | web server | front-end page |

WebSocket payload (**one message per hand**): required `{ keypoints: [21*D floats, crop-relative
0..1], handedness, confidence, ts }`, plus optional additive fields — `{gesture,
gesture_confidence}`, `{dynamic_gesture, dynamic_gesture_confidence}`, the per-hand `{interaction,
interaction_value}`, the **frame-placement** keys `{crop_left, crop_top, crop_right, crop_bottom,
frame_width, frame_height}` (this hand's source-frame crop box + frame size, so the browser draws it
at its real location), and the **fused** `{two_hand_interaction, two_hand_value}`. `interaction` /
`two_hand_interaction` come from `INTERACTION_CLASSES` (single-hand `tap` / `double_tap` / `hold` /
`drag`; two-hand `two_hand_zoom_in|out`, `two_hand_rotate_cw|ccw`, `two_hand_pan`).
ONNX: input `hand_crop` `[batch,3,128,128]` (CNN) / `hand_clip` `[batch,seq,3,128,128]` (temporal),
output `keypoints` `[batch,21,D]` / `[batch,seq,21,D]`, opset 17, dynamic `batch`.
# HandGestureRecognition
