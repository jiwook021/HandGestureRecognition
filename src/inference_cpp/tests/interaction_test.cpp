// Tests for the rule-based interaction detectors (single_hand_interaction_detector.h,
// two_hand_interaction_controller.h). Synthetic frame sequences drive each verb: tap, double_tap,
// hold, drag for single hand; zoom_in/out, rotate_cw/ccw, pan for two hands.

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "config.h"
#include "runtime_defaults.h"
#include "single_hand_interaction_detector.h"
#include "two_hand_interaction_controller.h"
#include "types.h"

namespace {

using omniedge::InteractionConfig;
using omniedge::SingleHandInteractionDetector;
using omniedge::TwoHandInteractionController;
namespace defaults = omniedge::defaults;

constexpr int kFrameW = 640;
constexpr int kFrameH = 480;
constexpr double kClosePinchDist = 0.02;     // < kPinchThreshold (0.12) -> pinching
constexpr double kOpenPinchDist = 0.30;      // > kPinchThreshold -> not pinching

// 21 crop-relative keypoints, all at origin except THUMB_TIP(4) and INDEX_FINGER_TIP(8) placed
// `separation` apart on x so the detector's pinch gate sees that distance.
std::vector<std::array<double, 2>> makeKeypoints(double separation) {
	std::vector<std::array<double, 2>> kps(defaults::kNumKeypoints, std::array<double, 2>{0.5, 0.5});
	kps[defaults::kThumbTipIndex] = {0.5, 0.5};
	kps[defaults::kIndexFingerTipIndex] = {0.5 + separation, 0.5};
	return kps;
}

InteractionConfig defaultInteractionConfig() {
	return InteractionConfig{};
}

TEST(SingleHandInteraction, PinchDownUpWithinClickWindowIsTap) {
	SingleHandInteractionDetector detector(defaultInteractionConfig());
	const std::array<double, 2> point{100.0, 100.0};

	ASSERT_TRUE(detector.addFrame(makeKeypoints(kClosePinchDist), point, kFrameW, kFrameH));  // down
	ASSERT_TRUE(detector.addFrame(makeKeypoints(kOpenPinchDist), point, kFrameW, kFrameH));   // up
	const auto result = detector.detect();
	EXPECT_EQ(result.name, std::string("tap"));
}

TEST(SingleHandInteraction, TwoTapsWithinDoubleTapWindowIsDoubleTap) {
	SingleHandInteractionDetector detector(defaultInteractionConfig());
	const std::array<double, 2> point{100.0, 100.0};

	// First tap: down, up.
	ASSERT_TRUE(detector.addFrame(makeKeypoints(kClosePinchDist), point, kFrameW, kFrameH));
	ASSERT_TRUE(detector.addFrame(makeKeypoints(kOpenPinchDist), point, kFrameW, kFrameH));
	// Second tap soon after (within doubleTapFrames): down, up.
	ASSERT_TRUE(detector.addFrame(makeKeypoints(kClosePinchDist), point, kFrameW, kFrameH));
	ASSERT_TRUE(detector.addFrame(makeKeypoints(kOpenPinchDist), point, kFrameW, kFrameH));

	const auto result = detector.detect();  // detect() consumes the pending flag, call once
	EXPECT_EQ(result.name, std::string("double_tap"));
}

TEST(SingleHandInteraction, HeldPinchBeyondHoldFramesIsHold) {
	SingleHandInteractionDetector detector(defaultInteractionConfig());
	const std::array<double, 2> point{100.0, 100.0};  // constant -> no drag

	const InteractionConfig cfg = defaultInteractionConfig();
	const int frames = cfg.holdFrames + 5;
	for (int i = 0; i < frames; ++i) {
		ASSERT_TRUE(detector.addFrame(makeKeypoints(kClosePinchDist), point, kFrameW, kFrameH));
	}
	const auto result = detector.detect();
	EXPECT_EQ(result.name, std::string("hold"));
}

TEST(SingleHandInteraction, SustainedMovingPinchIsDrag) {
	SingleHandInteractionDetector detector(defaultInteractionConfig());

	// Move the frame-space pinch point far enough that |last-first|/diagonal >= dragThreshold(0.04).
	// diagonal = hypot(640, 480) = 800; a 100px sweep -> 0.125 >> 0.04.
	const int frames = 6;
	for (int i = 0; i < frames; ++i) {
		const std::array<double, 2> point{100.0 + 20.0 * static_cast<double>(i), 100.0};
		ASSERT_TRUE(detector.addFrame(makeKeypoints(kClosePinchDist), point, kFrameW, kFrameH));
	}
	const auto result = detector.detect();
	EXPECT_EQ(result.name, std::string("drag"));
}

TEST(SingleHandInteraction, BadConfigThrows) {
	InteractionConfig cfg = defaultInteractionConfig();
	cfg.pinchThreshold = -1.0;
	EXPECT_THROW(SingleHandInteractionDetector{cfg}, std::runtime_error);
}

// --- Two-hand controller ------------------------------------------------------------------------ //

TwoHandInteractionController::HandSide makeSide(double x, double y) {
	TwoHandInteractionController::HandSide side;
	side.pinchPoint = {x, y};
	side.isPinching = true;
	return side;
}

TEST(TwoHandInteraction, GrowingDistanceIsZoomIn) {
	TwoHandInteractionController controller(defaultInteractionConfig());
	const double leftX = 200.0;
	for (int i = 0; i < 8; ++i) {
		const double rightX = 300.0 + 20.0 * static_cast<double>(i);  // distance grows linearly
		ASSERT_TRUE(controller.update(
			makeSide(leftX, 240.0), makeSide(rightX, 240.0), kFrameW, kFrameH));
	}
	EXPECT_EQ(controller.detect().name, std::string("two_hand_zoom_in"));
}

TEST(TwoHandInteraction, ShrinkingDistanceIsZoomOut) {
	TwoHandInteractionController controller(defaultInteractionConfig());
	const double leftX = 200.0;
	for (int i = 0; i < 8; ++i) {
		const double rightX = 460.0 - 20.0 * static_cast<double>(i);  // distance shrinks linearly
		ASSERT_TRUE(controller.update(
			makeSide(leftX, 240.0), makeSide(rightX, 240.0), kFrameW, kFrameH));
	}
	EXPECT_EQ(controller.detect().name, std::string("two_hand_zoom_out"));
}

TEST(TwoHandInteraction, RotationIsRotate) {
	TwoHandInteractionController controller(defaultInteractionConfig());
	// Keep inter-hand DISTANCE constant (so zoom does not fire); rotate the pair about its center.
	const std::array<double, 2> center{320.0, 240.0};
	const double radius = 100.0;
	const int frames = 8;
	for (int i = 0; i < frames; ++i) {
		const double angle = 0.05 * static_cast<double>(i);  // total > rotateThreshold(0.12) rad
		const double dx = radius * std::cos(angle);
		const double dy = radius * std::sin(angle);
		const auto left = makeSide(center[0] - dx, center[1] - dy);
		const auto right = makeSide(center[0] + dx, center[1] + dy);
		ASSERT_TRUE(controller.update(left, right, kFrameW, kFrameH));
	}
	const std::string name = controller.detect().name;
	EXPECT_TRUE(name == "two_hand_rotate_cw" || name == "two_hand_rotate_ccw") << name;
}

TEST(TwoHandInteraction, MidpointTranslationIsPan) {
	TwoHandInteractionController controller(defaultInteractionConfig());
	// Keep distance AND angle constant (rigid horizontal pair); translate the midpoint in y.
	const int frames = 8;
	for (int i = 0; i < frames; ++i) {
		const double y = 200.0 + 10.0 * static_cast<double>(i);  // midpoint drifts -> pan
		ASSERT_TRUE(controller.update(makeSide(260.0, y), makeSide(380.0, y), kFrameW, kFrameH));
	}
	EXPECT_EQ(controller.detect().name, std::string("two_hand_pan"));
}

TEST(TwoHandInteraction, BadConfigThrows) {
	InteractionConfig cfg = defaultInteractionConfig();
	cfg.zoomThreshold = 0.0;
	EXPECT_THROW(TwoHandInteractionController{cfg}, std::runtime_error);
}

}  // namespace
