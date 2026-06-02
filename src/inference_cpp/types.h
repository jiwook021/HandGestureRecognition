#pragma once

// Shared value types for the C++ inference worker. FROZEN: every unit includes this header and
// must use these exact definitions — do not redeclare `CropMessage`, `PoseInput`, etc. locally.
// Pure data only (no function bodies, per cpp-coding-standards.md).

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace omniedge {

// Real hand identity, parsed from the wire handedness string:
//   "Right" -> kRight, "Left" -> kLeft (see defaults::kHandednessRight / kHandednessLeft).
// All per-hand state is keyed by REAL handedness; the left-hand crop flip lives inside
// OnnxPoseWorker, so everything downstream sees true (un-mirrored) coordinates.
enum class Handedness { kLeft, kRight };

// Decoded 5-part crop message (the C++ counterpart of decode_crop_message in hand_localizer.py).
// Geometry is the hand's crop box + capture frame size, in source-frame pixels.
struct CropMessage {
	double ts = 0.0;                          // source capture timestamp (seconds)
	double confidence = 0.0;                  // MediaPipe detection confidence [0, 1]
	std::int32_t cropLeft = 0;                // crop box, full-frame pixels
	std::int32_t cropTop = 0;
	std::int32_t cropRight = 0;
	std::int32_t cropBottom = 0;
	std::int32_t frameWidth = 0;              // capture frame size, pixels
	std::int32_t frameHeight = 0;
	Handedness handedness = Handedness::kRight;
	std::vector<std::uint8_t> jpegBytes;      // opaque JPEG-encoded hand crop
	// OPTIONAL forwarded MediaPipe pose: crop-relative 21*2 (x,y interleaved) keypoints. Present
	// only on a 6-part message (localizer --emit-pose-landmarks). When set, the worker uses these
	// directly as the pose and skips the CNN (the hybrid mediapipe path). Real-hand, no mirror.
	std::optional<std::vector<float>> poseLandmarks;
};

// What OnnxPoseWorker::runInference consumes. The crop is the already-decoded BGR image
// (kCropSize x kCropSize x 3). handedness drives the left-hand mirror + per-hand temporal window.
// cv::Mat is a cheap ref-counted handle, so holding it by value is intentional and cheap.
struct PoseInput {
	cv::Mat cropBgr;
	Handedness handedness = Handedness::kRight;
};

// A resolved rule-based interaction: `name` is a value from defaults::kInteractionClasses
// (single-hand verbs for the per-hand field; two-hand verbs for the fused field). A result whose
// name == defaults::kInteractionNone is OMITTED from the JSON payload.
struct InteractionResult {
	std::string name;
	double value = 0.0;
};

// Optional (class label, confidence) for a softmax classifier head. Empty optional means the path
// did not run (disabled, or a temporal window still warming up) -> the field is omitted from JSON.
using ClassifierResult = std::optional<std::pair<std::string, float>>;

// Everything the per-hand pipeline produces for one crop, assembled by HandStateManager and
// serialized by MessageBuilder. The four WebSocket-required keys (keypoints / handedness /
// confidence / ts) come from `keypoints` here plus the originating CropMessage; every member below
// maps to an OPTIONAL, additive JSON field present only when that path ran.
struct HandPipelineOutput {
	std::vector<float> keypoints;                            // smoothed, length kNumKeypoints*coordDim
	ClassifierResult staticGesture;                          // {kGestureClasses[i], prob}
	ClassifierResult dynamicGesture;                         // {kDynamicGestureClasses[i], prob}
	std::optional<InteractionResult> singleHandInteraction;  // single-hand verb; omitted when "none"
	std::optional<InteractionResult> twoHandInteraction;     // fused two-hand verb; omitted when "none"
};

}  // namespace omniedge
