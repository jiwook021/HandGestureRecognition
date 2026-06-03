#pragma once

// Optional static (per-frame) gesture classifier (HaGRID 19-class). Consumes the same kCropSize
// BGR crop as the pose model. Disabled (no-op, enabled()==false) when Config.gestureOnnxPath is
// empty. C++ port of PoseWorker.infer_gesture in infer_server.py.

#include <string>
#include <utility>

#include <opencv2/core.hpp>
#include <tl/expected.hpp>

#include "config.h"
#include "image_preprocessor.h"
#include "onnx_session.h"
#include "types.h"

namespace omniedge {

class GestureClassifier {
public:
	GestureClassifier() = default;

	// Loads the model if Config.gestureOnnxPath is set; otherwise leaves the classifier disabled.
	// Throws std::runtime_error on a bad model path.
	void initialize(const Config& config);

	[[nodiscard]] bool enabled() const { return enabled_; }

	// Empty optional when disabled. Otherwise {kGestureClasses[argmax], softmax_prob}.
	[[nodiscard]] tl::expected<ClassifierResult, std::string> classify(const cv::Mat& cropBgr);

	void stop();

private:
	OnnxSession session_;
	ImagePreprocessor preprocessor_;
	std::string inputName_;
	std::string outputName_;
	bool enabled_ = false;
};

}  // namespace omniedge
