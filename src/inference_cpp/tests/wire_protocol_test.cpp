// Tests for decodeCropMessage (wire_protocol.h): the 5-part big-endian crop wire message decodes
// field-by-field, and the malformed branches (wrong part count, bad handedness) return errors.

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <zmq.hpp>

#include "runtime_defaults.h"
#include "test_support.h"
#include "types.h"
#include "wire_protocol.h"

namespace {

using omniedge::Handedness;
using omniedge::decodeCropMessage;
namespace defaults = omniedge::defaults;

constexpr double kTestTs = 1234.5;
constexpr double kTestConfidence = 0.875;
constexpr std::int32_t kLeftPx = 10;
constexpr std::int32_t kTopPx = 20;
constexpr std::int32_t kRightPx = 138;
constexpr std::int32_t kBottomPx = 148;
constexpr std::int32_t kFrameW = 640;
constexpr std::int32_t kFrameH = 480;

std::vector<zmq::message_t> makeMessage(const std::string& handedness) {
	std::vector<zmq::message_t> parts;
	parts.push_back(omniedge::test::makeDoublePart(kTestTs));
	parts.push_back(omniedge::test::makeDoublePart(kTestConfidence));
	parts.push_back(omniedge::test::makeGeometryPart(
		kLeftPx, kTopPx, kRightPx, kBottomPx, kFrameW, kFrameH));
	parts.push_back(omniedge::test::makeStringPart(handedness));
	parts.push_back(omniedge::test::makeBytesPart({0xFF, 0xD8, 0xFF, 0xD9}));
	return parts;
}

TEST(WireProtocol, RoundTripsAllFieldsRight) {
	const std::vector<zmq::message_t> parts = makeMessage(std::string(defaults::kHandednessRight));
	const auto decoded = decodeCropMessage(parts);
	ASSERT_TRUE(decoded.has_value()) << (decoded ? "" : decoded.error());

	EXPECT_DOUBLE_EQ(decoded->ts, kTestTs);
	EXPECT_DOUBLE_EQ(decoded->confidence, kTestConfidence);
	EXPECT_EQ(decoded->cropLeft, kLeftPx);
	EXPECT_EQ(decoded->cropTop, kTopPx);
	EXPECT_EQ(decoded->cropRight, kRightPx);
	EXPECT_EQ(decoded->cropBottom, kBottomPx);
	EXPECT_EQ(decoded->frameWidth, kFrameW);
	EXPECT_EQ(decoded->frameHeight, kFrameH);
	EXPECT_EQ(decoded->handedness, Handedness::kRight);
	ASSERT_EQ(decoded->jpegBytes.size(), std::size_t{4});
	EXPECT_EQ(decoded->jpegBytes.front(), std::uint8_t{0xFF});
	EXPECT_EQ(decoded->jpegBytes.back(), std::uint8_t{0xD9});
}

TEST(WireProtocol, ParsesLeftHandedness) {
	const std::vector<zmq::message_t> parts = makeMessage(std::string(defaults::kHandednessLeft));
	const auto decoded = decodeCropMessage(parts);
	ASSERT_TRUE(decoded.has_value());
	EXPECT_EQ(decoded->handedness, Handedness::kLeft);
}

TEST(WireProtocol, WrongPartCountReturnsError) {
	std::vector<zmq::message_t> parts = makeMessage(std::string(defaults::kHandednessRight));
	parts.pop_back();  // 4 parts instead of 5
	const auto decoded = decodeCropMessage(parts);
	EXPECT_FALSE(decoded.has_value());
}

TEST(WireProtocol, UnknownHandednessReturnsError) {
	const std::vector<zmq::message_t> parts = makeMessage("Sideways");
	const auto decoded = decodeCropMessage(parts);
	EXPECT_FALSE(decoded.has_value());
}

TEST(WireProtocol, MalformedGeometrySizeReturnsError) {
	std::vector<zmq::message_t> parts = makeMessage(std::string(defaults::kHandednessRight));
	parts[2] = zmq::message_t(std::size_t{3});  // geometry must be 24 bytes
	const auto decoded = decodeCropMessage(parts);
	EXPECT_FALSE(decoded.has_value());
}

TEST(WireProtocol, FivePartMessageHasNoPoseLandmarks) {
	const std::vector<zmq::message_t> parts = makeMessage(std::string(defaults::kHandednessRight));
	const auto decoded = decodeCropMessage(parts);
	ASSERT_TRUE(decoded.has_value());
	EXPECT_FALSE(decoded->poseLandmarks.has_value());
}

TEST(WireProtocol, SixPartMessageRoundTripsPoseLandmarks) {
	std::vector<float> landmarks(static_cast<std::size_t>(defaults::kKeypointFeatureDim));
	for (std::size_t i = 0; i < landmarks.size(); ++i) {
		landmarks[i] = static_cast<float>(i) * 0.01F;  // distinct, recoverable values
	}
	std::vector<zmq::message_t> parts = makeMessage(std::string(defaults::kHandednessRight));
	parts.push_back(omniedge::test::makeLandmarksPart(landmarks));

	const auto decoded = decodeCropMessage(parts);
	ASSERT_TRUE(decoded.has_value()) << (decoded ? "" : decoded.error());
	ASSERT_TRUE(decoded->poseLandmarks.has_value());
	ASSERT_EQ(decoded->poseLandmarks->size(), landmarks.size());
	for (std::size_t i = 0; i < landmarks.size(); ++i) {
		EXPECT_FLOAT_EQ(decoded->poseLandmarks->at(i), landmarks[i]);
	}
}

TEST(WireProtocol, MalformedPoseLandmarksSizeReturnsError) {
	std::vector<zmq::message_t> parts = makeMessage(std::string(defaults::kHandednessRight));
	parts.push_back(zmq::message_t(std::size_t{10}));  // must be kPoseLandmarkByteCount (168)
	const auto decoded = decodeCropMessage(parts);
	EXPECT_FALSE(decoded.has_value());
}

}  // namespace
