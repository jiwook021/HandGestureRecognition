// Front-end shared constants. Mirrors src/contracts.py EXACTLY — keep both in sync by hand.
//
// WebSocket message schema (pushed by the pose worker, consumed by app.js):
//   {
//     keypoints:  number[],  // flat, length NUM_KEYPOINTS * coordDim (21*2 or 21*3),
//                            //   row-major: kp0.x, kp0.y[, kp0.z], kp1.x, ...
//                            //   crop-relative, normalized [0,1]. coordDim = keypoints.length / 21
//     handedness: string,    // e.g. "Right"
//     confidence: number,    // [0,1]
//     ts:         number,    // timestamp (seconds)
//     // The fields below are OPTIONAL — present only when the worker runs the matching model;
//     // pose-only payloads omit them entirely, so consumers must tolerate their absence.
//     gesture?:            string,  // a static GESTURE_CLASSES name, e.g. "peace" (omitted if no model)
//     gesture_confidence?: number,  // [0,1] top-class softmax probability for `gesture`
//     dynamic_gesture?:            string,  // a temporal gesture name, e.g. "swipe_left" (omitted if no model)
//     dynamic_gesture_confidence?: number,  // [0,1] top-class softmax probability for `dynamic_gesture`
//     interaction?:       string,  // a single-hand interaction label (omitted if no model):
//                                   //   "none" | "tap" | "double_tap" | "hold" | "drag"
//     interaction_value?: number,  // raw interaction magnitude (NOT a percentage), e.g. pinch distance
//
//     // ----- Real-position placement (OPTIONAL) --------------------------------------------- //
//     // The hand's crop box in FULL-FRAME pixel coordinates and the capture frame size. With these
//     // the browser maps each crop-relative keypoint back to its true location in the frame so both
//     // hands render at their real, separated screen positions instead of overlapping in one crop.
//     //   frame px:  fx = crop_left + x*(crop_right-crop_left), fy = crop_top + y*(crop_bottom-crop_top)
//     //   canvas px: cx = fx/frame_width*canvas.width,          cy = fy/frame_height*canvas.height
//     // When ANY of these is absent (or frame size is 0) the consumer falls back to the legacy
//     // crop-relative-to-canvas mapping (x*canvas.width, y*canvas.height).
//     crop_left?:    number,  // hand crop box, FULL-FRAME px
//     crop_top?:     number,
//     crop_right?:   number,
//     crop_bottom?:  number,
//     frame_width?:  number,  // capture frame size, px (shared by both hands of a frame)
//     frame_height?: number,
//
//     // ----- Fused two-hand Apple-Vision-Pro interaction (OPTIONAL) ------------------------- //
//     // Rides on the per-hand messages; the same fused value may appear on either/both hands.
//     two_hand_interaction?: string,  // "two_hand_zoom_in" | "two_hand_zoom_out" |
//                                     //   "two_hand_rotate_cw" | "two_hand_rotate_ccw" | "two_hand_pan"
//     two_hand_value?:       number   // raw fused magnitude (NOT a percentage), e.g. zoom scale / angle
//   }
//
// The worker sends ONE message PER HAND per frame; `handedness` ("Left"/"Right") keys each.

// Canonical 21-keypoint layout (MediaPipe-Hands ordering) — mirrors contracts.KEYPOINT_NAMES.
export const KEYPOINT_NAMES = [
  "WRIST",
  "THUMB_CMC",
  "THUMB_MCP",
  "THUMB_IP",
  "THUMB_TIP",
  "INDEX_FINGER_MCP",
  "INDEX_FINGER_PIP",
  "INDEX_FINGER_DIP",
  "INDEX_FINGER_TIP",
  "MIDDLE_FINGER_MCP",
  "MIDDLE_FINGER_PIP",
  "MIDDLE_FINGER_DIP",
  "MIDDLE_FINGER_TIP",
  "RING_FINGER_MCP",
  "RING_FINGER_PIP",
  "RING_FINGER_DIP",
  "RING_FINGER_TIP",
  "PINKY_MCP",
  "PINKY_PIP",
  "PINKY_DIP",
  "PINKY_TIP",
];

export const NUM_KEYPOINTS = KEYPOINT_NAMES.length; // 21

// Skeleton edges [parent, child] — wrist-hub topology, mirrors contracts.SKELETON_EDGES (20 edges).
export const SKELETON_EDGES = [
  // thumb: wrist -> CMC -> MCP -> IP -> TIP
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  // index: wrist -> MCP -> PIP -> DIP -> TIP
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  // middle: wrist -> MCP -> PIP -> DIP -> TIP
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  // ring: wrist -> MCP -> PIP -> DIP -> TIP
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  // pinky: wrist -> MCP -> PIP -> DIP -> TIP
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];

// WebSocket the browser dials. Host "0.0.0.0" binds server-side (contracts.WEBSOCKET_HOST);
// clients connect to "localhost" on contracts.WEBSOCKET_PORT (8765).
export const WEBSOCKET_URL = "ws://localhost:8765";
