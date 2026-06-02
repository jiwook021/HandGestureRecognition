// Implementation of GestureClassifier — C++ port of PoseWorker.infer_gesture in
// src/inference/infer_server.py. Disabled (no-op) when Config.gestureOnnxPath is empty.

#include "gesture_classifier.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "geometry.h"
#include "runtime_defaults.h"

namespace omniedge {

void GestureClassifier::initialize(const Config& config) {
	if (!config.gestureOnnxPath.has_value() || config.gestureOnnxPath.value().empty()) {
		enabled_ = false;
		return;
	}

	session_.initialize(config.gestureOnnxPath.value(), config.useCuda);

	if (config.gestureInputName.has_value()) {
		inputName_ = config.gestureInputName.value();
	} else {
		std::string queried = session_.inputName(0);
		inputName_ = queried.empty() ? std::string(defaults::kOnnxInputNameGesture) : queried;
	}
	if (config.gestureOutputName.has_value()) {
		outputName_ = config.gestureOutputName.value();
	} else {
		std::string queried = session_.outputName(0);
		outputName_ = queried.empty() ? std::string(defaults::kOnnxOutputNameGesture) : queried;
	}

	enabled_ = true;
}

tl::expected<ClassifierResult, std::string> GestureClassifier::classify(const cv::Mat& cropBgr) {
	if (!enabled_) {
		return ClassifierResult{};  // success, no value — path did not run
	}

	tl::expected<std::vector<float>, std::string> preprocessed = preprocessor_.toChwRgb(cropBgr);
	if (!preprocessed.has_value()) {
		return tl::unexpected<std::string>(preprocessed.error());
	}
	const std::vector<float>& cropChw = preprocessed.value();

	const std::vector<std::int64_t> shape = {
		1, defaults::kRgbChannels, defaults::kCropSize, defaults::kCropSize};
	tl::expected<std::vector<float>, std::string> output =
		session_.runSingleInput(inputName_, outputName_, cropChw.data(), shape);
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

	if (bestIndex >= defaults::kGestureClasses.size()) {
		return tl::unexpected<std::string>(
			"gesture argmax index " + std::to_string(bestIndex) + " out of class-label range");
	}

	return ClassifierResult{std::make_pair(
		std::string(defaults::kGestureClasses[bestIndex]), probabilities[bestIndex])};
}

void GestureClassifier::stop() {
	session_ = OnnxSession{};
	enabled_ = false;
}

}  // namespace omniedge
