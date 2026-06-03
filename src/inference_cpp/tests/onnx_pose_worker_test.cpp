// Tests for OnnxPoseWorker: initialize (happy + bad path), runInference (happy for both
// handedness, malformed crop -> error branch with no crash). CPU EP forced (useCuda=false) so
// ASan stays clean.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "config.h"
#include "onnx_pose_worker.h"
#include "runtime_defaults.h"
#include "types.h"

namespace {

using omniedge::Config;
using omniedge::Handedness;
using omniedge::OnnxPoseWorker;
using omniedge::PoseInput;
namespace defaults = omniedge::defaults;

Config cpuConfig() {
	Config config;
	config.poseOnnxPath = std::string(OE_TEST_DATA_DIR) + "/dummy_pose_cnn.onnx";
	config.useCuda = false;  // force CPU EP: ASan + CUDA driver = false leaks
	return config;
}

cv::Mat makeCrop(int size) {
	return cv::Mat::zeros(size, size, CV_8UC3);
}

TEST(OnnxPoseWorker, InitializeHappyPathDetectsCnnAndCoordDim) {
	OnnxPoseWorker worker;
	ASSERT_NO_THROW(worker.initialize(cpuConfig()));
	EXPECT_FALSE(worker.isTemporal());
	EXPECT_EQ(worker.coordDim(), defaults::kDefaultCoordDim);
	worker.stop();
}

TEST(OnnxPoseWorker, InitializeBadPathThrows) {
	OnnxPoseWorker worker;
	Config config = cpuConfig();
	config.poseOnnxPath = std::string(OE_TEST_DATA_DIR) + "/does_not_exist.onnx";
	EXPECT_THROW(worker.initialize(config), std::runtime_error);
}

TEST(OnnxPoseWorker, RunInferenceRightHandFinite) {
	OnnxPoseWorker worker;
	ASSERT_NO_THROW(worker.initialize(cpuConfig()));

	PoseInput input;
	input.cropBgr = makeCrop(defaults::kCropSize);
	input.handedness = Handedness::kRight;

	const auto result = worker.runInference(input);
	ASSERT_TRUE(result.has_value()) << (result ? "" : result.error());
	EXPECT_EQ(result->size(),
		static_cast<std::size_t>(defaults::kNumKeypoints) * static_cast<std::size_t>(worker.coordDim()));
	for (const float value : result.value()) {
		EXPECT_TRUE(std::isfinite(value));
	}
	worker.stop();
}

TEST(OnnxPoseWorker, RunInferenceLeftHandFiniteExercisesUnmirror) {
	OnnxPoseWorker worker;
	ASSERT_NO_THROW(worker.initialize(cpuConfig()));

	PoseInput input;
	input.cropBgr = makeCrop(defaults::kCropSize);
	input.handedness = Handedness::kLeft;

	const auto result = worker.runInference(input);
	ASSERT_TRUE(result.has_value()) << (result ? "" : result.error());
	EXPECT_EQ(result->size(),
		static_cast<std::size_t>(defaults::kNumKeypoints) * static_cast<std::size_t>(worker.coordDim()));
	for (const float value : result.value()) {
		EXPECT_TRUE(std::isfinite(value));
	}
	worker.stop();
}

TEST(OnnxPoseWorker, RunInferenceMalformedCropReturnsErrorNoCrash) {
	OnnxPoseWorker worker;
	ASSERT_NO_THROW(worker.initialize(cpuConfig()));

	PoseInput input;
	input.cropBgr = makeCrop(defaults::kCropSize / 2);  // wrong size -> preprocessor rejects
	input.handedness = Handedness::kRight;

	const auto result = worker.runInference(input);
	EXPECT_FALSE(result.has_value());  // error branch, no abort -> ASan-clean
	worker.stop();
}

}  // namespace
