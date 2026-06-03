// Implementation of TwoHandModel — C++ port of PoseWorker.infer_two_hand_interaction in
// src/inference/infer_server.py. Shared [T, 84] pair window of full-frame (x, y) coords.

#include "two_hand_model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "geometry.h"
#include "runtime_defaults.h"

namespace omniedge {

namespace {

// Per-hand feature span inside the [84] vector (left occupies [0,42), right [42,84)).
constexpr std::size_t kPerHandDim = static_cast<std::size_t>(defaults::kKeypointFeatureDim);

// Fill `frame`'s [offset, offset+42) span with this hand's full-frame (x, y) / diagonal, or leave
// the zeros already present when the hand is absent.
void fillHand(
	std::array<float, defaults::kTwoHandFeatureDim>& frame, std::size_t offset,
	const std::vector<std::array<double, 2>>* frameKpts, double diagonal) {
	if (frameKpts == nullptr) {
		return;  // absent hand contributes its 42 zeros
	}
	for (std::size_t keypoint = 0;
		 keypoint < frameKpts->size() && offset + 2 * keypoint + 1 < frame.size(); ++keypoint) {
		frame[offset + 2 * keypoint] =
			static_cast<float>((*frameKpts)[keypoint][0] / diagonal);
		frame[offset + 2 * keypoint + 1] =
			static_cast<float>((*frameKpts)[keypoint][1] / diagonal);
	}
}

}  // namespace

void TwoHandModel::initialize(const Config& config) {
	seqLen_ = config.twoHandSeqLen;

	if (!config.twoHandOnnxPath.has_value() || config.twoHandOnnxPath.value().empty()) {
		enabled_ = false;
		return;
	}

	session_.initialize(config.twoHandOnnxPath.value(), config.useCuda);

	if (config.twoHandInputName.has_value()) {
		inputName_ = config.twoHandInputName.value();
	} else {
		std::string queried = session_.inputName(0);
		inputName_ = queried.empty() ? std::string(defaults::kOnnxInputNameTwoHand) : queried;
	}
	if (config.twoHandOutputName.has_value()) {
		outputName_ = config.twoHandOutputName.value();
	} else {
		std::string queried = session_.outputName(0);
		outputName_ = queried.empty() ? std::string(defaults::kOnnxOutputNameTwoHand) : queried;
	}

	enabled_ = true;
}

tl::expected<ClassifierResult, std::string> TwoHandModel::infer(
	const std::vector<std::array<double, 2>>* leftFrameKpts,
	const std::vector<std::array<double, 2>>* rightFrameKpts, int frameWidth, int frameHeight) {
	if (!enabled_) {
		return ClassifierResult{};
	}

	const double diagonal = geometry::frameDiagonal(frameWidth, frameHeight);
	if (diagonal <= 0.0) {
		return tl::unexpected<std::string>(
			"frame diagonal must be > 0; got " + std::to_string(frameWidth) + "x" +
			std::to_string(frameHeight));
	}

	std::array<float, defaults::kTwoHandFeatureDim> frame{};
	fillHand(frame, 0, leftFrameKpts, diagonal);
	fillHand(frame, kPerHandDim, rightFrameKpts, diagonal);

	window_.push_back(frame);
	while (static_cast<int>(window_.size()) > seqLen_) {
		window_.pop_front();
	}

	if (static_cast<int>(window_.size()) < seqLen_) {
		return ClassifierResult{};  // warming up
	}

	std::vector<float> clip;
	clip.reserve(window_.size() * defaults::kTwoHandFeatureDim);
	for (const std::array<float, defaults::kTwoHandFeatureDim>& windowFrame : window_) {
		clip.insert(clip.end(), windowFrame.begin(), windowFrame.end());
	}
	const std::vector<std::int64_t> shape = {1, seqLen_, defaults::kTwoHandFeatureDim};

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

	if (bestIndex >= defaults::kTwoHandInteractionClasses.size()) {
		return tl::unexpected<std::string>(
			"two-hand argmax index " + std::to_string(bestIndex) + " out of class range");
	}

	return ClassifierResult{std::make_pair(
		std::string(defaults::kTwoHandInteractionClasses[bestIndex]), probabilities[bestIndex])};
}

void TwoHandModel::stop() {
	session_ = OnnxSession{};
	window_.clear();
	enabled_ = false;
}

}  // namespace omniedge
