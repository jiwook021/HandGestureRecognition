// Per-hand rule-based interaction detector — direct port of SingleHandInteractionDetector in
// src/interaction/pinch_detector.py. CNN-only path => 2D pinch metric (no depth). See
// single_hand_interaction_detector.h for the contract (the header declares only the public API +
// state, so the tap/hold/drag logic lives inline in addFrame / detect below).

#include "single_hand_interaction_detector.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

#include "geometry.h"
#include "runtime_defaults.h"

namespace omniedge {

namespace {
constexpr double kIdleValue = 0.0;
constexpr double kLatchValue = 1.0;
// Single-hand verb names (subset of defaults::kInteractionClasses, pulled by literal so the label
// strings match the shared label space exactly — see pinch_detector.py).
constexpr std::string_view kTap = "tap";
constexpr std::string_view kDoubleTap = "double_tap";
constexpr std::string_view kHold = "hold";
constexpr std::string_view kDrag = "drag";
}  // namespace

SingleHandInteractionDetector::SingleHandInteractionDetector(const InteractionConfig& cfg)
	: windowFrames_(cfg.singleWindowFrames),
	  pinchThreshold_(cfg.pinchThreshold),
	  holdFrames_(cfg.holdFrames),
	  doubleTapFrames_(cfg.doubleTapFrames),
	  clickMaxFrames_(cfg.clickMaxFrames),
	  dragThreshold_(cfg.dragThreshold),
	  zScale_(cfg.zScale) {
	if (windowFrames_ < defaults::kMinFramesForDelta) {
		throw std::runtime_error("window_frames must be >= "
			+ std::to_string(defaults::kMinFramesForDelta) + ", got "
			+ std::to_string(windowFrames_));
	}
	if (pinchThreshold_ <= kIdleValue) {
		throw std::runtime_error("pinch_threshold must be positive, got "
			+ std::to_string(pinchThreshold_));
	}
	if (holdFrames_ < 1) {
		throw std::runtime_error("hold_frames must be >= 1, got " + std::to_string(holdFrames_));
	}
	if (doubleTapFrames_ < 1) {
		throw std::runtime_error("double_tap_frames must be >= 1, got "
			+ std::to_string(doubleTapFrames_));
	}
	if (clickMaxFrames_ < 1) {
		throw std::runtime_error("click_max_frames must be >= 1, got "
			+ std::to_string(clickMaxFrames_));
	}
	if (dragThreshold_ <= kIdleValue) {
		throw std::runtime_error("drag_threshold must be positive, got "
			+ std::to_string(dragThreshold_));
	}
	if (zScale_ <= kIdleValue) {
		throw std::runtime_error("z_scale must be positive, got " + std::to_string(zScale_));
	}
}

void SingleHandInteractionDetector::reset() {
	points_.clear();
	pinching_.clear();
	frameSize_.reset();
	frameCounter_ = 0;
	isPinching_ = false;
	pinchPoint_.reset();
	pinchDownFrame_.reset();
	lastTapFrame_.reset();
	tapPending_ = false;
	doubleTapPending_ = false;
}

tl::expected<void, std::string> SingleHandInteractionDetector::addFrame(
	const std::vector<std::array<double, 2>>& keypointsXy, std::array<double, 2> pinchPointFrame,
	int frameWidth, int frameHeight) {
	if (static_cast<int>(keypointsXy.size()) != defaults::kNumKeypoints) {
		return tl::unexpected<std::string>("keypoints_xy must have "
			+ std::to_string(defaults::kNumKeypoints) + " points, got "
			+ std::to_string(keypointsXy.size()));
	}
	if (frameWidth < defaults::kMinFrameDimension || frameHeight < defaults::kMinFrameDimension) {
		return tl::unexpected<std::string>("frame dimensions must be >= "
			+ std::to_string(defaults::kMinFrameDimension) + ", got ("
			+ std::to_string(frameWidth) + ", " + std::to_string(frameHeight) + ")");
	}
	frameSize_ = std::array<int, 2>{frameWidth, frameHeight};

	points_.push_back(pinchPointFrame);
	while (static_cast<int>(points_.size()) > windowFrames_) {
		points_.pop_front();
	}
	pinchPoint_ = pinchPointFrame;

	// 2D crop-space thumb-index distance (no depth on the CNN path).
	const std::array<double, 2>& thumb = keypointsXy[defaults::kThumbTipIndex];
	const std::array<double, 2>& index = keypointsXy[defaults::kIndexFingerTipIndex];
	const double deltaX = thumb[0] - index[0];
	const double deltaY = thumb[1] - index[1];
	const double distance = std::sqrt(deltaX * deltaX + deltaY * deltaY);
	const bool isPinchingNow = distance < pinchThreshold_;

	pinching_.push_back(isPinchingNow);
	while (static_cast<int>(pinching_.size()) > windowFrames_) {
		pinching_.pop_front();
	}

	// --- _update_tap_state: a DOWN then UP within clickMaxFrames_ arms a tap. --- //
	if (isPinchingNow && !isPinching_) {
		pinchDownFrame_ = frameCounter_;
	} else if (!isPinchingNow && isPinching_ && pinchDownFrame_.has_value()) {
		const int span = frameCounter_ - pinchDownFrame_.value();
		if (span <= clickMaxFrames_) {
			// --- _register_tap_release: promote to double-tap within doubleTapFrames_. --- //
			if (lastTapFrame_.has_value()
				&& frameCounter_ - lastTapFrame_.value() <= doubleTapFrames_) {
				doubleTapPending_ = true;
				lastTapFrame_.reset();
			} else {
				tapPending_ = true;
				lastTapFrame_ = frameCounter_;
			}
		}
		pinchDownFrame_.reset();
	}
	isPinching_ = isPinchingNow;

	++frameCounter_;
	return {};
}

InteractionResult SingleHandInteractionDetector::detect() {
	if (doubleTapPending_) {
		doubleTapPending_ = false;
		tapPending_ = false;
		return InteractionResult{std::string(kDoubleTap), kLatchValue};
	}
	if (tapPending_) {
		tapPending_ = false;
		return InteractionResult{std::string(kTap), kLatchValue};
	}

	if (static_cast<int>(points_.size()) < defaults::kMinFramesForDelta) {
		return InteractionResult{std::string(defaults::kInteractionNone), kIdleValue};
	}

	// --- _detect_drag: frame-space net pinch-point displacement (first-vs-last) while pinching. ---
	if (isPinching_ && frameSize_.has_value()) {
		const std::array<double, 2>& first = points_.front();
		const std::array<double, 2>& last = points_.back();
		const double deltaX = last[0] - first[0];
		const double deltaY = last[1] - first[1];
		const double diagonal = geometry::frameDiagonal(frameSize_->at(0), frameSize_->at(1));
		const double magnitude = std::sqrt(deltaX * deltaX + deltaY * deltaY) / diagonal;
		if (magnitude >= dragThreshold_) {
			return InteractionResult{std::string(kDrag), magnitude};
		}
	}

	// --- _detect_hold: pinch held continuously for more than holdFrames_. --- //
	if (isPinching_ && pinchDownFrame_.has_value()
		&& frameCounter_ - pinchDownFrame_.value() > holdFrames_) {
		return InteractionResult{std::string(kHold), kLatchValue};
	}

	return InteractionResult{std::string(defaults::kInteractionNone), kIdleValue};
}

}  // namespace omniedge
