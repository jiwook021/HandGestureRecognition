// Implementation of DynamicGestureRecognizer — C++ port of PoseWorker.infer_dynamic_gesture in
// src/inference/infer_server.py. Per-real-hand [T, 42] sliding window. Disabled when empty path.

#include "dynamic_gesture_recognizer.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "geometry.h"
#include "runtime_defaults.h"

namespace omniedge {

void DynamicGestureRecognizer::initialize(const Config& config) {
	seqLen_ = config.dynamicSeqLen;

	if (!config.dynamicOnnxPath.has_value() || config.dynamicOnnxPath.value().empty()) {
		enabled_ = false;
		return;
	}

	session_.initialize(config.dynamicOnnxPath.value(), config.useCuda);

	if (config.dynamicInputName.has_value()) {
		inputName_ = config.dynamicInputName.value();
	} else {
		std::string queried = session_.inputName(0);
		inputName_ = queried.empty() ? std::string(defaults::kOnnxInputNameDynamic) : queried;
	}
	if (config.dynamicOutputName.has_value()) {
		outputName_ = config.dynamicOutputName.value();
	} else {
		std::string queried = session_.outputName(0);
		outputName_ = queried.empty() ? std::string(defaults::kOnnxOutputNameDynamic) : queried;
	}

	enabled_ = true;
}

tl::expected<ClassifierResult, std::string> DynamicGestureRecognizer::recognize(
	const std::vector<std::array<double, 2>>& keypointsXy, Handedness handedness) {
	if (!enabled_) {
		return ClassifierResult{};
	}

	// Flatten this frame's (x, y) keypoints to [kKeypointFeatureDim] and append to the hand window.
	std::array<float, defaults::kKeypointFeatureDim> frame{};
	for (std::size_t keypoint = 0;
		 keypoint < keypointsXy.size() && 2 * keypoint + 1 < frame.size(); ++keypoint) {
		frame[2 * keypoint] = static_cast<float>(keypointsXy[keypoint][0]);
		frame[2 * keypoint + 1] = static_cast<float>(keypointsXy[keypoint][1]);
	}

	std::deque<std::array<float, defaults::kKeypointFeatureDim>>& window =
		handedness == Handedness::kLeft ? leftWindow_ : rightWindow_;
	window.push_back(frame);
	while (static_cast<int>(window.size()) > seqLen_) {
		window.pop_front();
	}

	if (static_cast<int>(window.size()) < seqLen_) {
		return ClassifierResult{};  // warming up — no prediction yet
	}

	// Build [1, T, 42] clip.
	std::vector<float> clip;
	clip.reserve(window.size() * defaults::kKeypointFeatureDim);
	for (const std::array<float, defaults::kKeypointFeatureDim>& windowFrame : window) {
		clip.insert(clip.end(), windowFrame.begin(), windowFrame.end());
	}
	const std::vector<std::int64_t> shape = {1, seqLen_, defaults::kKeypointFeatureDim};

	tl::expected<std::vector<float>, std::string> output =
		session_.runSingleInput(inputName_, outputName_, clip.data(), shape);
	if (!output.has_value()) {
		return tl::unexpected<std::string>(output.error());
	}

	const std::vector<float> probabilities = geometry::softmax(output.value());
	std::size_t bestIndex = 0;
	for (std::size_t index = 1; index < probabilities.size(); ++index) {
		if (probabilities[index] > probabilities[bestIndex]) {
			bestIndex = index;
		}
	}

	if (bestIndex >= defaults::kDynamicGestureClasses.size()) {
		return tl::unexpected<std::string>(
			"dynamic-gesture argmax index " + std::to_string(bestIndex) + " out of class range");
	}

	return ClassifierResult{std::make_pair(
		std::string(defaults::kDynamicGestureClasses[bestIndex]), probabilities[bestIndex])};
}

void DynamicGestureRecognizer::stop() {
	session_ = OnnxSession{};
	leftWindow_.clear();
	rightWindow_.clear();
	enabled_ = false;
}

}  // namespace omniedge
