#pragma once

// Per-hand rule-based Apple-Vision-Pro interaction detector. Direct port of
// SingleHandInteractionDetector in src/interaction/pinch_detector.py. The pinch gate uses the
// crop-relative THUMB_TIP<->INDEX_FINGER_TIP distance; drag is measured on the FRAME-SPACE pinch
// point over the window (normalized by the frame diagonal). Resolution priority on detect():
// double_tap > tap > drag > hold > none. CNN-only path => 2D pinch metric (no depth).

#include <array>
#include <deque>
#include <optional>
#include <vector>

#include <tl/expected.hpp>

#include "config.h"
#include "types.h"

namespace omniedge {

class SingleHandInteractionDetector {
public:
	explicit SingleHandInteractionDetector(const InteractionConfig& cfg);  // throws on bad config
	void reset();

	// keypointsXy: crop-relative [0,1] (kNumKeypoints points) — pinch DISTANCE gate only.
	// pinchPointFrame: thumb-index midpoint in FULL-FRAME pixels — the quantity that drags.
	[[nodiscard]] tl::expected<void, std::string> addFrame(
		const std::vector<std::array<double, 2>>& keypointsXy,
		std::array<double, 2> pinchPointFrame, int frameWidth, int frameHeight);

	[[nodiscard]] InteractionResult detect();  // name in single-hand subset of kInteractionClasses
	[[nodiscard]] bool isPinching() const { return isPinching_; }

private:
	int windowFrames_;
	double pinchThreshold_;
	int holdFrames_;
	int doubleTapFrames_;
	int clickMaxFrames_;
	double dragThreshold_;
	double zScale_;  // dormant (no depth on the CNN path)

	std::deque<std::array<double, 2>> points_;  // frame-space pinch points (cap windowFrames_)
	std::deque<bool> pinching_;
	std::optional<std::array<int, 2>> frameSize_;  // (width, height)

	int frameCounter_ = 0;
	bool isPinching_ = false;
	std::optional<std::array<double, 2>> pinchPoint_;
	std::optional<int> pinchDownFrame_;
	std::optional<int> lastTapFrame_;
	bool tapPending_ = false;
	bool doubleTapPending_ = false;
};

}  // namespace omniedge
