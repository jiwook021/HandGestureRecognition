#pragma once

// Optional LEARNED two-hand interaction model ([1, T, 84]). When enabled (Config.twoHandOnnxPath
// set) it REPLACES the rule-based TwoHandInteractionController. Maintains one shared pair window of
// [T, 84] = [left(21*2) || right(21*2)] FULL-FRAME (x,y) coords normalized by the frame diagonal
// sqrt(W^2+H^2); an absent hand contributes its 42 zeros. Port of
// PoseWorker.infer_two_hand_interaction in infer_server.py.

#include <array>
#include <deque>
#include <string>
#include <vector>

#include <tl/expected.hpp>

#include "config.h"
#include "onnx_session.h"
#include "types.h"

namespace omniedge {

class TwoHandModel {
public:
	TwoHandModel() = default;

	void initialize(const Config& config);  // throws std::runtime_error on a bad model path

	[[nodiscard]] bool enabled() const { return enabled_; }

	// left/right are FULL-FRAME (x,y) keypoints (length kNumKeypoints) or nullptr when that hand is
	// absent this frame. Appends one normalized [84] frame; empty optional until the window fills.
	// On a full window returns {kTwoHandInteractionClasses[argmax], prob}.
	[[nodiscard]] tl::expected<ClassifierResult, std::string> infer(
		const std::vector<std::array<double, 2>>* leftFrameKpts,
		const std::vector<std::array<double, 2>>* rightFrameKpts, int frameWidth, int frameHeight);

	void stop();

private:
	OnnxSession session_;
	std::string inputName_;
	std::string outputName_;
	bool enabled_ = false;
	int seqLen_ = defaults::kDefaultTwoHandSeqLen;
	std::deque<std::array<float, defaults::kTwoHandFeatureDim>> window_;
};

}  // namespace omniedge
