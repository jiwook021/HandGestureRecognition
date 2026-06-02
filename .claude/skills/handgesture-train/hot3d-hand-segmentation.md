# HOT3D Hand Segmentation — extracting ONLY the hand for pose training

> The canonical 21-keypoint layout (MediaPipe-Hands ordering) is **defined once in `SKILL.md`**.
> This doc references it; it is never re-pasted here. All targets emitted below are remapped into that layout.

Claims are tagged **[FACT]** (verified in primary repos/docs) or **[INFERENCE]** (reasoning beyond the sources).

## 1. TL;DR

Goal: produce `(crop, keypoints)` samples — a fixed-size **square crop of ONLY the right hand**, with 21 keypoints in the canonical layout (2D by default, 3D selectable).

This repo uses the **full HOT3D `v4.0.0` dataset** (VRS images + CSV/JSON), as shipped by the
`data/*_download_urls.json` manifests. [FACT, verified against the manifests] Read it with
**`projectaria_tools==1.5.1` + the `hot3d` repo `data_loaders/`**, project the GT hand pose, and
crop the right hand yourself (the loader in §4). There is no pre-cropped or pre-projected form in
play here — one reader stack, one loader.

## 2. What HOT3D gives you for hands

**Annotations** — both left and right hand carry two parameterizations: [FACT]

| Annotation | Landmarks | Params | Notes |
|---|---|---|---|
| **MANO** | `N_LANDMARKS=21` **[FACT]** | 778-vertex mesh, `beta` shape, wrist 6-DoF (`mano` thetas + wrist) | Standard, MediaPipe-comparable count |
| **UmeTrack** | ~21 **[INFERENCE]** (computed in code, not a hardcoded constant) | 20 `joint_angles` + 4×4 wrist matrix | **Native, MORE ACCURATE** — prefer for GT |

**No pixel segmentation masks are shipped.** [FACT] Only **2D amodal bounding boxes + per-stream visibility ratios**. `mask_*.csv` are frame-level visibility flags, NOT image masks. [FACT] A true mask can be rasterized from the 778-vertex MANO mesh (`get_hand_mesh_vertices()`, see §4) if needed. [FACT]

**The full-dataset `hand_data/*.jsonl` store pose PARAMETERS, not landmark coordinates.** [FACT, verified on `v4.0.0` `P0002`] Per frame (`{timestamp_ns, hand_poses}`), `hand_poses` is keyed by hand index `'0'`/`'1'`; **MANO** = `pose`(15) + `betas`(10) + `wrist_xform`, **UmeTrack** = `joint_angles`(22) + `wrist_xform` + `hand_confidence`. The 21 landmarks are **computed at load time** by running the hand model in the `hot3d` `data_loaders` (`get_hand_landmarks`) — never read directly from the file. This is why the landmark count is a code-time constant, not a stored field.

**Camera streams** [FACT]:

| Device | Stream | Type | Res / rate |
|---|---|---|---|
| Project Aria | `214-1` | RGB rolling-shutter | 1408×1408 @30fps |
| Project Aria | `1201-1`, `1201-2` | mono global-shutter | 640×480 @30fps |
| Quest3 | (2 front) | mono fisheye | 1280×1024 |

**Which hand is "right":** the hand-data providers return both hands per timestamp (keyed by hand index `'0'`/`'1'`); select the right-hand entry from the returned collection. [FACT]

## 3. Choosing a camera stream

Use Aria RGB **`214-1`** for the webcam-analog model — it is the closest analog to a desktop webcam (color, single forward sensor). [INFERENCE]

**Quest sequences have NO RGB VRS stream** — only mono fisheye (`1201-1`, `1201-2`); the
`*_preview_rgb.mp4` is a preview video, not a readable VRS stream. [FACT, verified on `v4.0.0` `P0002`]
So the **color** webcam-analog model trains on the **Aria subset (198 sequences, stream `214-1`)**;
the 226 Quest sequences are mono-only and would need a separate mono model or fisheye undistortion.

Caveat: HOT3D is **egocentric** (head-mounted, downward/forward hand view); a desktop webcam is exocentric (hand faces the camera). This viewpoint gap is a domain shift the model must absorb; data augmentation (rotation/flip) partly mitigates it. [INFERENCE] Quest fisheye streams add strong distortion and must be undistorted before use (see §4).

## 4. Loading the right hand from VRS

**On-disk layout** after running `dataset_downloader_base_main.py` and extracting the per-sequence
`ground_truth.zip` / `hand_data.zip` (verified on `v4.0.0`):

```
data/hot3d/<Hot3DAria|Hot3DQuest>/<P####_hash>/
  recording.vrs
  hand_data/mano_hand_pose_trajectory.jsonl       # pose params (landmarks computed at load)
  hand_data/umetrack_hand_pose_trajectory.jsonl   # joint_angles + wrist (preferred GT)
  hand_data/umetrack_hand_user_profile.json
  ground_truth/box2d_hands.csv     # stream_id, hand_index(0/1), x/y min/max px, visibility_ratio[%]
  ground_truth/camera_models.json  # per-stream calibration (list)
  ground_truth/metadata.json       # participant_id, headset, recording_name, object lists
  ground_truth/masks/mask_hand_visible.csv          # timestamp, stream_id, mask(bool)
  ground_truth/masks/mask_hand_pose_available.csv
```

**Participant-wise split:** read `participant_id` directly from each sequence's
`ground_truth/metadata.json` (e.g. `"P0002"`) and split on that — no subject in both train/val.
[FACT, verified] (More reliable than parsing the `P####_hash` directory prefix.) Slice each
sequence's frames into **150-frame clips** for the temporal (GRU/Transformer) models.

```python
# projectaria_tools + hot3d data_loaders
from hot3d.data_loaders import Hot3dDataProvider   # repo: facebookresearch/hot3d

CANON_FROM_UME = build_index_map()  # §5, same idea as MANO map

def iter_right_hand_crops_vrs(seq_path, stream_id="214-1", pad=0.3, size=224, want_3d=False):
    p = Hot3dDataProvider(seq_path)
    ume = p.umetrack_hand_data_provider          # prefer UmeTrack (more accurate)
    cam = get_calibration(p, stream_id)          # projectaria_tools CalibrationData

    for ts in timestamps(p, stream_id):
        coll = ume.get_pose_at_timestamp(
            timestamp_ns=ts, time_query_options=..., time_domain=...,
            acceptable_time_delta=None,          # -> Optional[HandPose3dCollectionWithDt]
        )
        if coll is None:
            continue
        right = select_right_hand(coll)          # both hands returned; pick the right
        lm3d = ume.get_hand_landmarks(right)     # 3D world-coord landmarks (torch.Tensor)

        px = stack([cam.project(pt) for pt in lm3d])   # projectaria_tools project(): world->pixel
        x0, y0, x1, y1 = px[:,0].min(), px[:,1].min(), px[:,0].max(), px[:,1].max()
        box = square_and_pad(x0, y0, x1, y1, pad)      # CANONICAL crop convention (§6)

        frame = get_image(p, stream_id, ts)
        crop = undistort_and_crop(frame, cam, box, size)  # Aria RGB: undistort + cv2 crop
        kpts = lm3d[CANON_FROM_UME] if want_3d else (px[CANON_FROM_UME] - box[:2])
        yield crop, kpts
```

Notes:
- 2D boxes directly (skip projection): `HandBox2dProvider.get_bbox_at_timestamp(stream_id, timestamp_ns, time_query_options, time_domain) -> Optional[HandBox2dCollectionWithDt]`; each `HandBox2d` has `box2d` (`AlignedBox2d` with `.left/.top/.right/.bottom` px) + `visibility_ratio`. [FACT]
- For fisheye (Quest) streams, undistort with the toolkit camera chain — `CameraModel.crop()` / `warp_image(src_camera, dst_crop_camera, src_image)` (dst-window→eye→world→src-eye→src-window, `cv2.remap`, negative-z depth masking). [FACT] For Aria RGB, undistort then `cv2` crop is sufficient. [INFERENCE]
- Mesh available via `get_hand_mesh_vertices()` if a rasterized mask is wanted. [FACT]

## 5. Remapping HOT3D landmarks → canonical 21 ordering

HOT3D's MANO/UmeTrack landmark order is **not** the canonical MediaPipe order used by the model and overlay. A remap is **mandatory** during extraction. [FACT]

- Define **one** index array (e.g. `CANON_FROM_MANO`, length 21) that maps each canonical slot (0=WRIST … 20=PINKY_TIP, per `SKILL.md`) to the source landmark index. Define it **once** in the loader, reuse it everywhere; never redefine it per file. [FACT]
- UmeTrack landmark indexing differs from MANO, so it needs its own map (`CANON_FROM_UME`). Verify both against `SKILL.md` finger/joint semantics before training — a silent ordering mismatch trains a correct-looking but wrong model. [INFERENCE]
- 2D vs 3D changes only whether you keep `z`: apply the same index map, then either project to pixels (2D) or keep the 3D coordinate. The remap is identical in both modes.

## 6. Crop-convention consistency with inference

Training crops come from **projecting HOT3D GT**; inference crops come from **MediaPipe**. The model must see the **same input distribution**, so both must apply the identical canonical convention — defined authoritatively in `handgesture-infer`: square crop around the right-hand bbox, fixed padding ratio, fixed output size `S`, consistent centering/rotation. [FACT (requirement)]

Concrete API path:
- **Train:** build the crop in `square_and_pad(...)` + undistort/`warp_image(...)` so a projected hand box maps to a fixed `S×S` framing; record `S` as the canonical size. [INFERENCE]
- **Infer:** MediaPipe's right-hand bbox feeds the **same** `square_and_pad` + resize to `S`. Any divergence (different pad ratio, no undistort) is a train/test distribution gap. [INFERENCE]

**Visibility filtering:** keep samples with hand visibility **> 0.1**. [FACT] Heavily occluded frames have unreliable 2D targets; drop or down-weight them. [INFERENCE] Read visibility from `ground_truth/box2d_hands.csv` `visibility_ratio[%]` and/or the boolean `ground_truth/masks/mask_hand_visible.csv` + `mask_hand_pose_available.csv`. [FACT, verified]

## 7. Common pitfalls

- **Wrong `projectaria_tools` version** — the VRS loader requires **`==1.5.1`**. [FACT]
- **Left/right confusion** — always select the right hand from the returned collection. [FACT]
- **Ordering mismatch** — forgetting the canonical remap, or reusing the MANO map for UmeTrack. [FACT/INFERENCE]
- **Fisheye not undistorted** — Quest streams distort hands; undistort before cropping. [FACT]
- **Subject leakage** — split participant-wise, not frame-wise. [FACT (requirement)]
- **Assuming masks exist** — there are none; only boxes + visibility. [FACT]

## 8. Sources

- HOT3D dataset — https://huggingface.co/datasets/projectaria/hot3d
- `hot3d` repo (full-dataset `data_loaders/`) — https://github.com/facebookresearch/hot3d
- HOT3D paper — https://arxiv.org/abs/2411.19167
- UmeTrack paper — https://arxiv.org/abs/2211.00099
- ECCV2024 Hand Tracking Challenge — https://arxiv.org/abs/2409.19362
