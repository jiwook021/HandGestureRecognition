#pragma once

// Optional dynamic (temporal) gesture recognizer. Maintains a per-real-hand sliding window of
// [T, 42] flattened (x,y) keypoints; once full, runs the model -> {kDynamicGestureClasses[argmax],
// prob}. Disabled (no-op) when Config.dynamicOnnxPath is empty. Port of
// PoseWorker.infer_dynamic_gesture in infer_server.py. Input "keypoint_clip" [1, T, 42].

#include <array>
#include <deque>
#include <string>
#include <vector>

#include <tl/expected.hpp>

#include "config.h"
#include "onnx_session.h"
#include "types.h"

namespace omniedge {

class DynamicGestureRecognizer {
public:
	DynamicGestureRecognizer() = default;

	void initialize(const Config& config);  // throws std::runtime_error on a bad model path

	[[nodiscard]] bool enabled() const { return enabled_; }

	// Appends this hand's crop-relative (x,y) keypoints (length kNumKeypoints) to its window.
	// Empty optional while disabled or until the window reaches dynamicSeqLen frames.
	[[nodiscard]] tl::expected<ClassifierResult, std::string> recognize(
		const std::vector<std::array<double, 2>>& keypointsXy, Handedness handedness);

	void stop();

private:
	OnnxSession session_;
	std::string inputName_;
	std::string outputName_;
	bool enabled_ = false;
	int seqLen_ = defaults::kDefaultDynamicSeqLen;
	std::deque<std::array<float, defaults::kKeypointFeatureDim>> leftWindow_;
	std::deque<std::array<float, defaults::kKeypointFeatureDim>> rightWindow_;
};

}  // namespace omniedge
