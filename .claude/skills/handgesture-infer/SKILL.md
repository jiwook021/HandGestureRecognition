---
name: handgesture-infer
description: Use when generating the real-time webcam hand-tracking inference code — GStreamer capture, MediaPipe right-hand localizer, the pose worker (Python or C++ ONNX Runtime), and the WebSocket web front-end that overlays the hand skeleton. Fans out generation across parallel subagents.
trigger: /handgesture-infer
---

# handgesture-infer

## Overview

A **codegen** skill: it generates the live inference pipeline that runs a model trained by
`handgesture-train` against the webcam and streams hand-pose keypoints (plus optional gesture /
interaction labels) to a browser. It owns the authoritative **IPC + crop contract** that the other
skills reference. The pose worker is generated in **C++ (ONNX Runtime)**

The localizer and worker support **both hands** (real handedness), the worker can attach a
**selectable recognizer** on top of pose — a **static** per-frame gesture classifier or a
**dynamic** (temporal keypoint-sequence) one — and an always-on **rule-based Apple-Vision-Pro
interaction detector** (single-hand tap/double_tap/hold/drag + fused two-hand zoom/rotate/pan).
Each crop carries its source-frame **crop box** + frame size, so the worker measures interactions
in **frame space** and the browser renders each hand at its **real** frame location. All of these
enrich the WebSocket payload with optional, additive fields.

**REQUIRED BACKGROUND:** Use `superpowers:dispatching-parallel-agents` for the fan-out.
Run `handgesture-setup` first; train a model with `handgesture-train`; bring the pipeline up with
`handgesture-orchestrate`.

## When to Use

- Generating/regenerating the capture, localizer, pose worker, or web front-end.
- Switching the pose worker between Python and C++.

## Authoritative contract (hand to EVERY subagent verbatim)

**Processes & IPC:**
- **Capture** (Python, `src/capture/gstreamer_capture.py`): GStreamer from `/dev/video0`
  (webcam attached per `handgesture-setup`) → publishes JPEG frames + timestamp on
  **ZMQ PUB `tcp://127.0.0.1:5555`**.
- **Localizer** (Python, always, `src/localize/hand_localizer.py`): SUB frames from `5555`,
  run **MediaPipe Hands**, select hand(s) by **real handedness** via
  `locate_hands(frame, landmarker, hands={right,left,both})` and the **`--hands` flag (default
  `both`)**, produce one crop **per hand** per the **canonical crop convention** (identical to
  `handgesture-train`), publish each crop on **ZMQ `tcp://127.0.0.1:5557`**.
  MediaPipe is the cropper only; the trained model produces the pose.
  - **Crop wire format** (`encode_crop_message` / `decode_crop_message`, `CROP_MESSAGE_PART_COUNT`
    = **5 parts**): `[timestamp !d, confidence !d, geometry !6i, handedness, crop]`.
    The geometry part carries the hand's **crop_box** `(left, top, right, bottom)` + **frame_width**
    + **frame_height** in source pixels. `decode_crop_message ->
    (crop_bytes, handedness, confidence, timestamp, crop_box, frame_width, frame_height)`. The
    crop_box + frame size travel downstream so the worker can compute frame-space interactions and
    the front-end can place each hand at its real frame location.
- **Pose worker** — **Python OR C++**, selected by flag: SUB crops from `5557` → run model →
  keypoints. **C++ replaces only the model-execution core**; it consumes already-localized
  crops over ZMQ `5557`. Capture + MediaPipe stay Python regardless of language (avoid the
  MediaPipe-in-C++/Bazel trap).
  - Python: `src/inference/infer_server.py` (onnxruntime), hosts the WebSocket. Drives **both
    hands from the single right-hand pose model**: a **LEFT** crop is horizontally flipped before
    inference and its predicted keypoint x are un-mirrored afterwards (`x -> 1 - x`), so Left and
    Right share one model while keeping **independent per-hand state** (pose-clip window, dynamic
    keypoint window, interaction detector keyed by real handedness). On top of pose it can attach
    a **static gesture classifier** (`--gesture-onnx`) and/or a **dynamic keypoint-sequence
    recognizer** (`--dynamic-onnx`), and runs a **rule-based interaction detector** unless
    `--no-interaction`. The supervisor's `--arch` maps to these worker flags (it is NOT a worker
    flag).
  - C++: `src/inference_cpp/` (ONNX Runtime, CMake against
    `/usr/local/onnxruntime/lib/cmake/onnxruntime`); a small Python WebSocket bridge relays
    its keypoint output if the C++ worker doesn't host the socket itself.
    - **Pinned worker API** (namespace `omniedge`; impl **and** the GoogleTest subagent use these
      exact names): class **`OnnxPoseWorker`** with `void initialize(const Config&)` (throws
      `std::runtime_error` on a bad model/config), `tl::expected<std::vector<float>, std::string>
      runInference(const <crop buffer>&)` (returns `21*D` keypoints), and `void stop()`
      (PAIR-socket wakeup, returns promptly).
- **WebSocket `ws://0.0.0.0:8765`** (`src/contracts.py:KeypointMessage` / `build_keypoint_message`):
  pushes **one message PER HAND**. The **four required keys** are always present:
  `{keypoints, handedness, confidence, ts}` (`keypoints` flat, length `21 × D`). Each enrichment
  is an **optional, additive** field, present only when that path ran: `{gesture,
  gesture_confidence}` (static, a `GESTURE_CLASSES` name), `{dynamic_gesture,
  dynamic_gesture_confidence}` (a `DYNAMIC_GESTURE_CLASSES` name), `{interaction,
  interaction_value}` (per-hand rule-based interaction, an `INTERACTION_CLASSES` name). Two more
  optional groups support the wide-screen UI + AVP set: the **frame-placement** keys `{crop_left,
  crop_top, crop_right, crop_bottom, frame_width, frame_height}` (this hand's crop box + frame size
  in source px, so the browser places it at its real location), and the **fused two-hand**
  `{two_hand_interaction, two_hand_value}` (an `INTERACTION_CLASSES` name; rides on the per-hand
  messages). With nothing attached the payload is the byte-identical four-key pose-only message.

**Recognizers (static vs dynamic) & interactions:**
- **Static gesture** (`checkpoints/gesture_cnn/model.onnx`, HaGRID 19-class): per-frame crop →
  `gesture_logits` → softmax → `{gesture, gesture_confidence}`.
- **Dynamic gesture** (`checkpoints/dynamic_{gru,transformer}/model.onnx`): per-hand sliding
  window of `[T, 42]` (x,y) keypoints → `dynamic_gesture_logits` over the 8
  `DYNAMIC_GESTURE_CLASSES` (`idle,zoom_in,zoom_out,click,swipe_left,swipe_right,swipe_up,
  swipe_down`) → `{dynamic_gesture, dynamic_gesture_confidence}`.
- **Rule-based Apple-Vision-Pro interaction detector** (tap, double tap, pinch hold, pinch and drag, zoom, rotate)(`src/interaction/pinch_detector.py`):
  deterministic visionOS-style path that runs alongside the trained dynamic model over its OWN
  `INTERACTION_CLASSES` label space (deliberately separate from `DYNAMIC_GESTURE_CLASSES` — different
  vocabularies, not interchangeable). The THUMB_TIP↔INDEX_FINGER_TIP
  midpoint is mapped through the hand's **crop_box** into **FRAME space** so motion is measured
  where the hand actually is — that crop_box is exactly what makes drag / zoom / rotate / pan work
  (crop-relative coordinates alone are blind to where the hand sits in the frame).
  - **Single-hand** (`SingleHandInteractionDetector`, per real hand, priority
    `double_tap > tap > drag > hold`): pinch down-then-up → `tap`; two quick taps → `double_tap`;
    a pinch held still → `hold`; a moving sustained pinch (frame-space displacement over the
    window) → `drag`. Emitted as `{interaction, interaction_value}`.
  - **Two-hand** (`TwoHandInteractionController`, one shared instance fed both hands paired by
    timestamp, priority `zoom > rotate > pan`): inter-hand distance growing/shrinking →
    `two_hand_zoom_in` / `two_hand_zoom_out`; inter-hand angle change → `two_hand_rotate_cw` /
    `two_hand_rotate_ccw`; midpoint translation → `two_hand_pan`. Emitted as
    `{two_hand_interaction, two_hand_value}`. Frame-space magnitudes are normalized by the frame
    diagonal so thresholds are resolution-independent.

**Checkpoints (real-hand models):**
- **Pose:** `checkpoints_rh/cnn/model.onnx` — real-hand CNN (MobileNetV3), the supervisor's
  default pose model.
- **Gesture:** static `checkpoints/gesture_cnn/`; dynamic `checkpoints/dynamic_{gru,transformer}/`.

**Crop convention (authoritative — `handgesture-train` references this):** square crop around the
right-hand bbox, fixed padding ratio, fixed input size, consistent centering/rotation. The
MediaPipe localizer produces it live; `handgesture-train`'s GT-projection crops MUST match it so
the model sees one input distribution.

**Keypoint ordering:** the model output + the overlay skeleton use the **canonical 21-keypoint
layout defined in `handgesture-train/SKILL.md`** (MediaPipe-Hands ordering). The web front-end's
skeleton edges must match it.

**Web front-end (`src/web/{index.html,app.js,constants.js}`):** a **wide, full-frame** responsive
canvas (skeletons only, no video) whose internal pixel buffer is set to the reported capture frame
size and whose CSS fills the viewport width while preserving the **frame aspect ratio**. It stores
the freshest pose **per handedness** and draws **both skeletons** each frame at their **real,
separated** positions — mapping crop-relative keypoints → frame px (via `crop_box`) → canvas px —
expiring a hand that stops streaming (Right cyan / Left orange; falls back to crop-relative
fill if the frame-placement fields are absent). Status tiles show per-hand `gesture` /
`dynamic_gesture` / `interaction`, plus a **prominent two-hand interaction** tile fed by
`two_hand_interaction` (which may ride on either hand's message).

## Run commands

**Offline demos** (single image / video; `--arch` selects the recognizer, `--hands` selects the
hand(s); pose stays `--pose-onnx`):

```bash
# static gesture on an image (cnn = checkpoints/gesture_cnn/model.onnx)
python -m src.demo_image --image in.jpg --arch cnn --hands both \
    --pose-onnx checkpoints_rh/cnn/model.onnx --out out.jpg
# dynamic gesture + interactions on a video (gru|transformer)
python -m src.demo_video --video in.mp4 --arch transformer --hands both \
    --pose-onnx checkpoints_rh/cnn/model.onnx --out out.mp4
```

**Live worker** (the supervisor normally launches this — see `handgesture-orchestrate`; direct
invocation takes explicit recognizer flags, NOT `--arch`):

```bash
python -m src.inference.infer_server --onnx checkpoints_rh/cnn/model.onnx \
    --gesture-onnx checkpoints/gesture_cnn/model.onnx \
    --dynamic-onnx checkpoints/dynamic_transformer/model.onnx   # --no-interaction to disable
```

**Selectable pose provider.** Both `infer_server` and the supervisor take `--pose-provider
{cnn,mediapipe}` (default **`cnn`**, the inline ONNX path — fastest, backward-compatible).
`mediapipe` uses its own landmarks. The live providers live in `src/inference/pose_providers.py`
(`predict_crop(crop_bgr) -> (keypoints_xy, keypoints_z_or_None)`). The demos (`demo_image`,
`demo_video`) accept `--pose-provider` too.

**Smoothing & 3D pinch.** The worker applies per-hand **One-Euro temporal smoothing**
(`src/interaction/smoothing.py`, `KeypointSmoother`) before gesture/interaction (cuts keypoint jitter
~68%; `--no-smoothing` to disable). When the provider supplies depth (MediaPipe z),
`SingleHandInteractionDetector` switches to a **3D thumb-index distance** for pinch (2D fallback
otherwise).

## Coding standards

**Python units** (capture, localizer, the Python pose worker, the WebSocket bridge) follow
**[`handgesture-train/python-coding-standards.md`](../handgesture-train/python-coding-standards.md)** —
the single Python standard for the repo. Their tests follow
**[`handgesture-train/python-testing-standards.md`](../handgesture-train/python-testing-standards.md)** —
the single Python **testing** standard (pytest + `pytest-benchmark`).

**C++ path (mandatory):** all generated C++ MUST comply with **[cpp-coding-standards.md](cpp-coding-standards.md)**
(OmniEdge_AI standard: C++20, `-Wall -Wextra -Wpedantic -Werror`, ASan/UBSan, tab indent,
`tl::expected` error model, `#pragma once`, no `new`/`delete`, `cudaMemcpyAsync`, `spdlog`,
`nlohmann::json`, no magic numbers, full naming conventions, etc.). C++ **tests** comply with
**[cpp-testing-standards.md](cpp-testing-standards.md)** (GoogleTest, `ctest`, sanitizers on in the
test build). **Hand both files verbatim to every C++ codegen subagent.** Modules without
`MessageRouter` need their own PAIR socket for immediate `zmq::poll()` wakeup on `stop()`.

## Generation procedure (fan-out)

1. Confirm the language flag (Python vs C++ pose worker) and the trained model path / `.onnx`.
2. **Dispatch parallel subagents — one per unit**, each handed the contract (and C++ subagents
   also handed `cpp-coding-standards.md`):
   - `src/capture/gstreamer_capture.py`
   - `src/localize/hand_localizer.py`
   - the pose worker — `src/inference/infer_server.py` (Python) **or** `src/inference_cpp/`
     (C++ ONNX Runtime + `CMakeLists.txt`)
   - `src/web/{index.html,app.js}` — webcam display + skeleton overlay from the WebSocket.
   - **Test subagents** (target the pinned APIs only):
     - **Python** `tests/` (handed `python-testing-standards.md`): pytest for capture, localizer,
       and `infer_server.py` on **synthetic frames**, plus the ZMQ `5555→5557→worker→WebSocket`
       flow asserting the pinned `{keypoints, handedness, confidence, ts}` JSON with `21×D`
       keypoints.
     - **C++** `src/inference_cpp/tests/` (handed `cpp-testing-standards.md`): GoogleTest for the
       pinned `OnnxPoseWorker` API + the canonical inference benchmark.
3. **Integrate & smoke-test**: frames flow 5555→5557→worker; browser receives keypoint JSON
   and draws the skeleton. Run `pytest -m "not dataset and not benchmark"` and (C++ path) `ctest`.

## Testing & Benchmarks

Every codegen run also emits tests against the **real** APIs — pytest for Python units
(**[python-testing-standards.md](../handgesture-train/python-testing-standards.md)**), GoogleTest
for the C++ worker (**[cpp-testing-standards.md](cpp-testing-standards.md)**):

- **Python** (`tests/`): unit tests for capture / localizer / `infer_server.py` on synthetic
  frames; an **end-to-end ZMQ flow** test — publish a synthetic frame on `5555`, run the localizer
  and worker, assert the WebSocket emits `{keypoints, handedness, confidence, ts}` with `21×D`
  keypoints. `@pytest.mark.dataset`/`gpu` gate anything needing real data/CUDA.
- **C++** (`src/inference_cpp/tests/`): GoogleTest against the pinned `OnnxPoseWorker` —
  `initialize()` happy/bad-path (throws `std::runtime_error`), `runInference()` value vs error
  branch (`21*D` finite keypoints), the ZMQ `5557` e2e + prompt `stop()` (PAIR-socket wakeup), and
  ONNX node-shape `[*, 21, D]` checks. Built with sanitizers on; run via `ctest`.
- **Canonical inference benchmark:** latency (median/p95 ms) + throughput (FPS) for the worker —
  a GoogleTest timing test (`bench_infer_test.cpp`, `EXPECT_LE(medianMs, kMaxLatencyMs)` loose
  default, CPU/CUDA EP noted) for the C++ path, and `@pytest.mark.benchmark` for the Python path.
  Reports to JSON.

**Shared dummy `.onnx` fixture:** both suites validate the **same** generated dummy model (NOT a
trained one) — `[*, 21, D]` output with named dynamic axes — produced by `handgesture-train`'s
`export_onnx.py`; this keeps the C++ session test and `handgesture-train`'s round-trip parity test
agreed on the ONNX contract.

**Honest pose-accuracy bake-off:** the truthful accuracy number is the **held-out FreiHAND
evaluation set** (`src/benchmark/freihand_eval.py`, `FreiHandEvalBenchmark`), scored through the
provider abstraction `src/benchmark/pose_provider.py` (`PoseProvider` + `bench_provider`) so every
candidate (cnn / mediapipe) is measured on identical samples for PCK / MPJPE / FPS. Results
in `validation/POSE_BAKEOFF.md` (cnn_realhands' true held-out PCK@0.2 is 0.95, not the
optimistic 0.99 measured on training images).

## Common Mistakes

- **Crop drift** from `handgesture-train`'s convention → model sees an unfamiliar input.
- **Putting MediaPipe in the C++ path** — keep localization in Python; C++ does ONNX only.
- **Treating the WebSocket payload as gesture-only** — the four base keys (keypoints, handedness,
  confidence, ts) are ALWAYS required; gesture / dynamic_gesture / interaction are optional add-ons.
- **Mirroring the LEFT hand wrong** — flip the crop in, un-mirror x (`x -> 1 - x`) out, and keep
  per-hand state keyed by REAL handedness; never share one window across both hands.
- **C++ ignoring the standards** — every C++ subagent must receive `cpp-coding-standards.md`.
- **No PAIR-socket wakeup** in a non-`MessageRouter` C++ module → `stop()` blocks on `poll()`.
- **Tests naming symbols the impl didn't emit** → use the pinned `OnnxPoseWorker` API and the
  contract paths/JSON, never invented names.
- **C++ test build without sanitizers** → enable `-DOE_SANITIZE=ON` (ASan/UBSan) per
  `cpp-testing-standards.md`; a benchmark or worker test without it hides UB.
