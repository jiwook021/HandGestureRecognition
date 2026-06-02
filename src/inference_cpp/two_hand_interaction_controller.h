#pragma once

// Two-hand rule-based interaction controller. Direct port of TwoHandInteractionController in
// src/interaction/pinch_detector.py. One shared instance is fed BOTH hands per paired frame; it
// buffers inter-hand geometry only when both hands are present and pinching (riding through up to
// graceFrames consecutive gaps). detect() priority: zoom > rotate > pan > none. Distances/pan are
// fractions of the frame diagonal; angle deltas are in radians.

#include <array>
#include <deque>
#include <optional>

#include <tl/expected.hpp>

#include "config.h"
#include "types.h"

namespace omniedge {

class TwoHandInteractionController {
public:
	// One hand's contribution to a paired frame: its frame-space pinch point + pinch gate.
	struct HandSide {
		std::array<double, 2> pinchPoint{0.0, 0.0};
		bool isPinching = false;
	};

	explicit TwoHandInteractionController(const InteractionConfig& cfg);  // throws on bad config
	void reset();

	// left/right are nullopt when that hand is absent this frame. Buffers inter-hand distance,
	// angle, and midpoint only when both are present and pinching.
	[[nodiscard]] tl::expected<void, std::string> update(
		const std::optional<HandSide>& left, const std::optional<HandSide>& right, int frameWidth,
		int frameHeight);

	[[nodiscard]] InteractionResult detect();  // name in two-hand subset of kInteractionClasses

private:
	int windowFrames_;
	double zoomThreshold_;
	double rotateThreshold_;
	double panThreshold_;
	int graceFrames_;

	std::deque<double> distances_;
	std::deque<double> angles_;
	std::deque<std::array<double, 2>> midpoints_;
	std::optional<std::array<int, 2>> frameSize_;  // (width, height)
	int missStreak_ = 0;
};

}  // namespace omniedge
