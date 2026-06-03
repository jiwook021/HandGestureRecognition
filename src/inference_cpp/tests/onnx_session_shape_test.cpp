// Shape-contract test: load the dummy fixture via OnnxSession and assert the export contract
// (input "hand_crop", output "keypoints" of declared shape [dynamic_batch, 21, 2]).

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "onnx_session.h"
#include "runtime_defaults.h"

namespace {

namespace defaults = omniedge::defaults;

std::string fixturePath() {
	return std::string(OE_TEST_DATA_DIR) + "/dummy_pose_cnn.onnx";
}

TEST(OnnxSessionShape, IoNamesMatchExportContract) {
	omniedge::OnnxSession session;
	ASSERT_NO_THROW(session.initialize(fixturePath(), /*useCuda=*/false));

	EXPECT_EQ(session.inputName(0), std::string(defaults::kOnnxInputNameCnn));
	EXPECT_EQ(session.outputName(0), std::string(defaults::kOnnxOutputName));
	EXPECT_EQ(session.inputRank(0), defaults::kCnnInputRank);
}

TEST(OnnxSessionShape, OutputShapeHasDynamicBatchAnd21x2) {
	omniedge::OnnxSession session;
	ASSERT_NO_THROW(session.initialize(fixturePath(), /*useCuda=*/false));

	const std::vector<std::int64_t> shape = session.outputShape(0);
	ASSERT_EQ(shape.size(), std::size_t{3});
	EXPECT_LT(shape[0], std::int64_t{0});  // dynamic "batch" axis is negative
	EXPECT_EQ(shape[1], std::int64_t{defaults::kNumKeypoints});
	EXPECT_EQ(shape[2], std::int64_t{defaults::kDefaultCoordDim});
}

}  // namespace
