---
name: handgesture-setup
description: Use when preparing the WSL/NVIDIA environment for the HOT3D hand-tracking project — attaching the USB webcam, installing GStreamer/ZeroMQ/PyTorch-CUDA/projectaria_tools/MediaPipe/ONNX Runtime, and verifying the HOT3D dataset and GPU before training, inference, or orchestration.
trigger: /handgesture-setup
---

# handgesture-setup

## Overview

Provision the WSL+NVIDIA environment for the HOT3D egocentric hand-tracking project so that
`handgesture-train`, `handgesture-infer`, and `handgesture-orchestrate` can run. This is a procedural
checklist, not a codegen skill — it installs tools and verifies prerequisites.

## When to Use

- First-time setup of the project on a new WSL machine.
- The webcam isn't visible in WSL (`/dev/video0` missing).
- `torch.cuda.is_available()` returns `False`, or `projectaria_tools` fails to read VRS.
- Before invoking any other `handgesture-*` skill.

Do NOT use this to generate project code — that's `handgesture-train` / `handgesture-infer`.

## Quick Reference

| Concern | Command / check |
|:--|:--|
| Attach USB webcam (Windows host PowerShell, admin) | `usbipd attach --wsl --busid 5-1` |
| Verify webcam in WSL | `ls -l /dev/video0` |
| GStreamer | `gst-launch-1.0 --version` |
| CUDA in PyTorch | `python -c "import torch; print(torch.cuda.is_available())"` |
| ONNX Runtime C++ | `ls /usr/local/onnxruntime/lib/cmake/onnxruntime` |
| Manifests present | `ls data/*_download_urls.json` (Hot3DQuest / Hot3DAria / Hot3DAssets) |
| Dataset downloaded | `ls data/hot3d/Hot3DAria/P*/` (per-sequence `recording.vrs` + `ground_truth/` + `hand_data/`) |

## Procedure

1. **Attach the webcam.** On the **Windows host** (admin PowerShell), run
   `usbipd attach --wsl --busid 5-1`. In WSL, confirm `/dev/video0` exists. The bus id may
   differ — list with `usbipd list` and pick the camera.
2. **System packages (WSL):** install GStreamer tooling + plugins
   (`gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good
   gstreamer1.0-plugins-bad`) and `libzmq3-dev`.
3. **Python environment:** create a venv/conda env and install PyTorch with the CUDA build
   matching your driver, plus `projectaria_tools` (HOT3D toolkit), `mediapipe`, `onnx`,
   `onnxruntime` (or `onnxruntime-gpu`), `pyzmq`, `websockets`, `opencv-python`, `pyyaml`.
   Verify `torch.cuda.is_available()` is `True`.
4. **ONNX Runtime C++:** confirm the CMake package config exists at
   `/usr/local/onnxruntime/lib/cmake/onnxruntime` (used by the C++ inference path in
   `handgesture-infer`).
5. **Smoke-test capture:** run a minimal `gst-launch-1.0 v4l2src device=/dev/video0 !
   videoconvert ! fakesink` to confirm frames flow.
6. **Dataset (manual prerequisite):** HOT3D is license-gated and has its **own** downloader —
   **not** the generic `aria_dataset_downloader`. After accepting the license on the HOT3D site
   you get `*_download_urls.json` manifests (already in `data/`: `Hot3DQuest_`, `Hot3DAria_`,
   `Hot3DAssets_`). Download with the `hot3d` repo's `dataset_downloader_base_main.py` (needs
   `projectaria_tools==1.5.1`), e.g.:
   ```
   python3 dataset_downloader_base_main.py -c data/Hot3DAria_download_urls.json \
       -o data/hot3d --data_types all            # or one sequence: --sequence_name P0003_c701bd11
   ```
   This is the **`v4.0.0` full dataset** (VRS + per-sequence `ground_truth.zip` / `hand_data.zip`),
   ~857 GB total (Quest 226 + Aria 198 seqs). The manifests carry SHA1 checksums, and the signed
   `download_url`s **expire ~14 days after export** — download promptly or re-export from the HOT3D
   site if they 403. The color webcam-analog model only needs the **Aria** subset. Confirm a
   sequence loads with `projectaria_tools` / the `hot3d` `data_loaders/`. Skills do NOT auto-download it.

## Common Mistakes

- **Webcam not attached** — `usbipd attach` must be re-run after each replug/reboot; it runs
  on the Windows host, not in WSL.
- **CUDA/driver mismatch** — installing the CPU PyTorch wheel; install the CUDA-matched build.
- **Missing dataset** — `data/hot3d/` empty because the license form wasn't completed or the
  downloader wasn't run; `data/` only holds the `*_download_urls.json` manifests until then.
- **Expired manifest URLs** — the signed `download_url`s lapse ~14 days after export; re-export
  from the HOT3D site if downloads start returning 403.
- **Wrong downloader** — using the generic `aria_dataset_downloader` instead of HOT3D's own
  `dataset_downloader_base_main.py`.
- **VRS read failures** — wrong `projectaria_tools` version; HOT3D `v4.0.0` needs **`==1.5.1`**.
