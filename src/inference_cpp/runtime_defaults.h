#pragma once

// Compile-time defaults and contract constants for the C++ inference worker.
//
// These mirror the authoritative Python values in `src/contracts.py`,
// `src/inference/infer_server.py`, `src/interaction/smoothing.py`,
// `src/interaction/pinch_detector.py`, and `src/localize/hand_localizer.py`. The C++ worker
// MUST stay byte-compatible on the wire and in the WebSocket JSON, so every value here has a
// single Python counterpart. No magic numbers elsewhere — pull from here or from `Config`.

#include <array>
#include <cstddef>
#include <string_view>

namespace omniedge::defaults {

// --- IPC endpoints / ports (contracts.py) ----------------------------------------------------- //
inline constexpr std::string_view kCapturePubEndpoint = "tcp://127.0.0.1:5555";
inline constexpr std::string_view kCropPubEndpoint = "tcp://127.0.0.1:5557";
inline constexpr std::string_view kControlEndpoint = "tcp://127.0.0.1:5556";
inline constexpr std::string_view kWebsocketHost = "0.0.0.0";
inline constexpr int kWebsocketPort = 8765;

// --- Canonical 21-keypoint layout (MediaPipe ordering) ---------------------------------------- //
inline constexpr int kNumKeypoints = 21;
inline constexpr int kWristIndex = 0;            // KEYPOINT_NAMES.index("WRIST")
inline constexpr int kThumbTipIndex = 4;         // KEYPOINT_NAMES.index("THUMB_TIP")
inline constexpr int kIndexFingerTipIndex = 8;   // KEYPOINT_NAMES.index("INDEX_FINGER_TIP")

// --- Crop convention (contracts.py) ----------------------------------------------------------- //
inline constexpr int kCropSize = 128;            // CROP_SIZE — crop is kCropSize x kCropSize px
inline constexpr int kRgbChannels = 3;
inline constexpr float kPixelMax = 255.0F;       // PIXEL_MAX — 8-bit normalization divisor
inline constexpr double kMirrorOrigin = 1.0;     // MIRROR_ORIGIN — left-hand x un-mirror: x -> 1 - x

// --- Keypoint coordinate dimension D ---------------------------------------------------------- //
inline constexpr int kDefaultCoordDim = 2;       // DEFAULT_COORD_DIM
inline constexpr int kMinCoordDim = 2;
inline constexpr int kMaxCoordDim = 3;

// --- Crop wire format (hand_localizer.py) ----------------------------------------------------- //
// 5-part ZMQ message: [ts !d, confidence !d, geometry !6i, handedness(utf8), jpeg bytes].
// geometry int32 order: left, top, right, bottom, frame_width, frame_height (big-endian / "!").
inline constexpr std::size_t kCropMessagePartCount = 5;   // CROP_MESSAGE_PART_COUNT
// OPTIONAL 6th part: forwarded MediaPipe pose landmarks (crop-relative 21*2 float32, big-endian),
// emitted by the localizer under --emit-pose-landmarks for the cpp-onnx + mediapipe hybrid path.
inline constexpr std::size_t kCropMessagePartCountWithPose = 6;
inline constexpr std::size_t kGeometryFieldCount = 6;     // "!6i"
inline constexpr std::size_t kDoubleByteCount = 8;        // "!d" — IEEE-754 double, big-endian
inline constexpr std::size_t kInt32ByteCount = 4;
inline constexpr std::size_t kFloatByteCount = 4;         // IEEE-754 float32

// --- Temporal windows ------------------------------------------------------------------------- //
inline constexpr int kDefaultSeqLen = 16;            // DEFAULT_SEQ_LEN (pose temporal clip)
inline constexpr int kDefaultDynamicSeqLen = 16;     // DEFAULT_DYNAMIC_SEQ_LEN
inline constexpr int kDefaultTwoHandSeqLen = 16;     // DEFAULT_TWO_HAND_SEQ_LEN
inline constexpr int kKeypointFeatureDim = 2 * kNumKeypoints;        // 42 — dynamic model [T,42]
inline constexpr int kTwoHandFeatureDim = 2 * kNumKeypoints * 2;     // 84 — two-hand model [T,84]
// Forwarded-landmark wire part: 21*2 float32 = 168 bytes (crop-relative x,y interleaved). //
inline constexpr std::size_t kPoseLandmarkByteCount =
	static_cast<std::size_t>(kKeypointFeatureDim) * kFloatByteCount;

// --- Handedness wire strings + defaults ------------------------------------------------------- //
inline constexpr std::string_view kHandednessRight = "Right";   // maps to Handedness::kRight
inline constexpr std::string_view kHandednessLeft = "Left";     // maps to Handedness::kLeft
inline constexpr double kDefaultConfidence = 1.0;               // DEFAULT_CONFIDENCE

// --- ONNX I/O names (contracts.py). Queried via GetInputName/GetOutputName at init; ----------- //
// these are the EXPECTED values + a `Config` override seam (do NOT hardcode "frames"/"output"). //
inline constexpr std::string_view kOnnxInputNameCnn = "hand_crop";
inline constexpr std::string_view kOnnxInputNameTemporal = "hand_clip";
inline constexpr std::string_view kOnnxOutputName = "keypoints";
inline constexpr std::string_view kOnnxInputNameGesture = "hand_crop";
inline constexpr std::string_view kOnnxOutputNameGesture = "gesture_logits";
inline constexpr std::string_view kOnnxInputNameDynamic = "keypoint_clip";
inline constexpr std::string_view kOnnxOutputNameDynamic = "dynamic_gesture_logits";
inline constexpr std::string_view kOnnxInputNameTwoHand = "two_hand_keypoint_clip";
inline constexpr std::string_view kOnnxOutputNameTwoHand = "two_hand_interaction_logits";
inline constexpr std::string_view kOnnxDynamicAxisBatch = "batch";
inline constexpr std::string_view kOnnxDynamicAxisSeq = "seq";
inline constexpr int kOnnxOpset = 17;

// Pose model rank auto-detection: 4 = CNN [B,C,S,S]; 5 = temporal [B,T,C,S,S]. //
inline constexpr std::size_t kCnnInputRank = 4;
inline constexpr std::size_t kTemporalInputRank = 5;

// --- Execution providers (infer_server.py) ---------------------------------------------------- //
inline constexpr std::string_view kCudaProvider = "CUDAExecutionProvider";
inline constexpr std::string_view kCpuProvider = "CPUExecutionProvider";

// --- One-Euro smoothing (smoothing.py) -------------------------------------------------------- //
inline constexpr double kSmoothMinCutoff = 1.0;   // DEFAULT_MIN_CUTOFF
inline constexpr double kSmoothBeta = 0.01;       // DEFAULT_BETA
inline constexpr double kSmoothDCutoff = 1.0;     // DEFAULT_D_CUTOFF
inline constexpr double kMinTimeDelta = 1e-6;     // MIN_TIME_DELTA

// --- Single-hand interaction (pinch_detector.py SingleHandInteractionDetector) ---------------- //
inline constexpr int kSingleWindowFrames = 16;    // window_frames
inline constexpr double kPinchThreshold = 0.12;   // pinch_threshold
inline constexpr int kHoldFrames = 18;            // hold_frames
inline constexpr int kDoubleTapFrames = 14;       // double_tap_frames
inline constexpr int kClickMaxFrames = 8;         // click_max_frames
inline constexpr double kDragThreshold = 0.04;    // drag_threshold
inline constexpr double kZScale = 1.0;            // z_scale (dormant; CNN-only path has no depth)
inline constexpr int kMinFramesForDelta = 2;      // MIN_FRAMES_FOR_DELTA
inline constexpr int kMinFrameDimension = 1;      // MIN_FRAME_DIMENSION

// --- Two-hand interaction (pinch_detector.py TwoHandInteractionController) --------------------- //
inline constexpr int kTwoHandWindowFrames = 12;   // window_frames
inline constexpr double kZoomThreshold = 0.03;    // zoom_threshold
inline constexpr double kRotateThreshold = 0.12;  // rotate_threshold
inline constexpr double kPanThreshold = 0.04;     // pan_threshold
inline constexpr int kGraceFrames = 3;            // DEFAULT_GRACE_FRAMES

// --- Control plane / loop timing (infer_server.py) -------------------------------------------- //
inline constexpr std::string_view kStageName = "infer";   // STAGE_NAME
inline constexpr int kZmqPollTimeoutMs = 100;             // ZMQ_POLL_TIMEOUT_MS
inline constexpr double kHeartbeatPeriodS = 2.0;          // HEARTBEAT_PERIOD_S
inline constexpr int kHeartbeatRecvTimeoutMs = 1000;      // HEARTBEAT_RECV_TIMEOUT_MS
inline constexpr int kSocketLingerMs = 0;                 // SOCKET_LINGER_MS
inline constexpr int kDefaultIoThreads = 1;

// Crop-ingest staleness control (the Python SUB sets NEITHER — a C++ latency win). //
inline constexpr int kCropReceiveHighWaterMark = 2;       // small RCVHWM: drop stale crops

// --- Benchmark guardrail (bench_infer_test.cpp) ----------------------------------------------- //
inline constexpr double kMaxLatencyMs = 250.0;   // loose: must not flake on CPU CI
inline constexpr int kBenchWarmupIters = 10;
inline constexpr int kBenchMeasureIters = 100;

// --- Label spaces (index == integer class id; contracts.py) ----------------------------------- //
inline constexpr std::array<std::string_view, 19> kGestureClasses = {
	"call", "dislike", "fist", "four", "like", "mute", "ok", "one", "palm", "peace",
	"peace_inverted", "rock", "stop", "stop_inverted", "three", "three2", "two_up",
	"two_up_inverted", "no_gesture"};

inline constexpr std::array<std::string_view, 8> kDynamicGestureClasses = {
	"idle", "zoom_in", "zoom_out", "click", "swipe_left", "swipe_right", "swipe_up", "swipe_down"};

inline constexpr std::array<std::string_view, 10> kInteractionClasses = {
	"none", "tap", "double_tap", "hold", "drag", "two_hand_zoom_in", "two_hand_zoom_out",
	"two_hand_rotate_cw", "two_hand_rotate_ccw", "two_hand_pan"};

inline constexpr std::array<std::string_view, 6> kTwoHandInteractionClasses = {
	"none", "two_hand_zoom_in", "two_hand_zoom_out", "two_hand_rotate_cw", "two_hand_rotate_ccw",
	"two_hand_pan"};

// The interaction "none" sentinel — a result with this name is OMITTED from the JSON payload. //
inline constexpr std::string_view kInteractionNone = "none";

}  // namespace omniedge::defaults
