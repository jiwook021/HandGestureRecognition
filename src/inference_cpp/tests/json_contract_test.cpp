// Tests for MessageBuilder (message_builder.h): the four required WebSocket keys + frame-placement
// keys are always present with correct types; a non-finite required value drops the whole frame;
// optional fields appear only when set; a non-finite optional float omits just that key.

#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "message_builder.h"
#include "runtime_defaults.h"
#include "types.h"

namespace {

using omniedge::CropMessage;
using omniedge::Handedness;
using omniedge::HandPipelineOutput;
using omniedge::InteractionResult;
using omniedge::MessageBuilder;
namespace defaults = omniedge::defaults;

constexpr std::size_t kKeypointFlatLen = static_cast<std::size_t>(defaults::kNumKeypoints)
	* static_cast<std::size_t>(defaults::kDefaultCoordDim);

CropMessage makeCrop() {
	CropMessage crop;
	crop.ts = 12.5;
	crop.confidence = 0.9;
	crop.cropLeft = 10;
	crop.cropTop = 20;
	crop.cropRight = 138;
	crop.cropBottom = 148;
	crop.frameWidth = 640;
	crop.frameHeight = 480;
	crop.handedness = Handedness::kRight;
	return crop;
}

HandPipelineOutput makePoseOnly() {
	HandPipelineOutput output;
	output.keypoints.assign(kKeypointFlatLen, 0.25F);
	return output;
}

TEST(JsonContract, PoseOnlyHasRequiredAndFramePlacementKeys) {
	MessageBuilder builder;
	const auto json = builder.build(makeCrop(), makePoseOnly());
	ASSERT_TRUE(json.has_value());

	const nlohmann::json parsed = nlohmann::json::parse(json.value());
	ASSERT_TRUE(parsed.contains("keypoints"));
	ASSERT_TRUE(parsed["keypoints"].is_array());
	EXPECT_EQ(parsed["keypoints"].size(), kKeypointFlatLen);
	ASSERT_TRUE(parsed.contains("handedness"));
	EXPECT_TRUE(parsed["handedness"].is_string());
	EXPECT_EQ(parsed["handedness"].get<std::string>(), std::string(defaults::kHandednessRight));
	ASSERT_TRUE(parsed.contains("confidence"));
	EXPECT_TRUE(parsed["confidence"].is_number());
	ASSERT_TRUE(parsed.contains("ts"));
	EXPECT_TRUE(parsed["ts"].is_number());

	// Frame-placement keys are always known from the crop message.
	for (const char* key : {"crop_left", "crop_top", "crop_right", "crop_bottom",
			"frame_width", "frame_height"}) {
		EXPECT_TRUE(parsed.contains(key)) << key;
	}

	// Optional paths did not run -> their keys are absent.
	EXPECT_FALSE(parsed.contains("gesture"));
	EXPECT_FALSE(parsed.contains("interaction"));
	EXPECT_FALSE(parsed.contains("two_hand_interaction"));
}

TEST(JsonContract, NonFiniteKeypointDropsFrame) {
	HandPipelineOutput output = makePoseOnly();
	output.keypoints[3] = std::numeric_limits<float>::quiet_NaN();
	MessageBuilder builder;
	EXPECT_FALSE(builder.build(makeCrop(), output).has_value());
}

TEST(JsonContract, OptionalFieldsAppearWhenSet) {
	HandPipelineOutput output = makePoseOnly();
	output.staticGesture = std::make_pair(std::string("palm"), 0.8F);
	output.dynamicGesture = std::make_pair(std::string("zoom_in"), 0.7F);
	output.singleHandInteraction = InteractionResult{std::string("tap"), 1.0};
	output.twoHandInteraction = InteractionResult{std::string("two_hand_zoom_in"), 0.5};

	MessageBuilder builder;
	const auto json = builder.build(makeCrop(), output);
	ASSERT_TRUE(json.has_value());
	const nlohmann::json parsed = nlohmann::json::parse(json.value());

	EXPECT_EQ(parsed.value("gesture", std::string{}), std::string("palm"));
	EXPECT_TRUE(parsed.contains("gesture_confidence"));
	EXPECT_EQ(parsed.value("dynamic_gesture", std::string{}), std::string("zoom_in"));
	EXPECT_EQ(parsed.value("interaction", std::string{}), std::string("tap"));
	EXPECT_EQ(parsed.value("two_hand_interaction", std::string{}), std::string("two_hand_zoom_in"));
}

TEST(JsonContract, NoneInteractionIsOmitted) {
	HandPipelineOutput output = makePoseOnly();
	output.singleHandInteraction = InteractionResult{std::string(defaults::kInteractionNone), 0.0};

	MessageBuilder builder;
	const auto json = builder.build(makeCrop(), output);
	ASSERT_TRUE(json.has_value());
	const nlohmann::json parsed = nlohmann::json::parse(json.value());
	EXPECT_FALSE(parsed.contains("interaction"));
}

TEST(JsonContract, NonFiniteOptionalFloatOmitsKeyButKeepsFrame) {
	HandPipelineOutput output = makePoseOnly();
	output.staticGesture =
		std::make_pair(std::string("palm"), std::numeric_limits<float>::infinity());

	MessageBuilder builder;
	const auto json = builder.build(makeCrop(), output);
	ASSERT_TRUE(json.has_value());  // frame still emitted
	const nlohmann::json parsed = nlohmann::json::parse(json.value());
	EXPECT_TRUE(parsed.contains("gesture"));               // label string still ships
	EXPECT_FALSE(parsed.contains("gesture_confidence"));   // non-finite float omitted
}

}  // namespace
