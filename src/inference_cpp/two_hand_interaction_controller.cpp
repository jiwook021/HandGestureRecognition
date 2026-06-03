// Two-hand rule-based interaction controller — direct port of TwoHandInteractionController in
// src/interaction/pinch_detector.py. See two_hand_interaction_controller.h for the contract; the
// header declares only the public API + state, so the net-change / zoom / rotate / pan helpers are
// inlined here.

#include "two_hand_interaction_controller.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

#include "geometry.h"
#include "runtime_defaults.h"

namespace omniedge {

namespace {
constexpr double kIdleValue = 0.0;
constexpr double kMidpointDivisor = 2.0;
// Two-hand verb names (subset of defaults::kInteractionClasses).
constexpr std::string_view kZoomIn = "two_hand_zoom_in";
constexpr std::string_view kZoomOut = "two_hand_zoom_out";
constexpr std::string_view kRotateCw = "two_hand_rotate_cw";
constexpr std::string_view kRotateCcw = "two_hand_rotate_ccw";
constexpr std::string_view kPan = "two_hand_pan";

// Net change of a series over its window via a least-squares line fit: slope * (count - 1).
// Direct port of _net_change_over_window: noise-robust, sign-stable; for a perfectly linear series
// it equals values.back() - values.front().
[[nodiscard]] double netChangeOverWindow(const std::deque<double>& values) {
	const std::size_t count = values.size();
	if (count < static_cast<std::size_t>(defaults::kMinFramesForDelta)) {
		return kIdleValue;
	}
	const double n = static_cast<double>(count);
	double sumX = 0.0;
	double sumY = 0.0;
	for (std::size_t i = 0; i < count; ++i) {
		sumX += static_cast<double>(i);
		sumY += values[i];
	}
	const double meanX = sumX / n;
	const double meanY = sumY / n;
	double denominator = 0.0;
	double numerator = 0.0;
	for (std::size_t i = 0; i < count; ++i) {
		const double xCentered = static_cast<double>(i) - meanX;
		denominator += xCentered * xCentered;
		numerator += xCentered * (values[i] - meanY);
	}
	if (denominator == kIdleValue) {  // degenerate (shouldn't happen for count >= 2)
		return kIdleValue;
	}
	const double slope = numerator / denominator;
	return slope * (n - 1.0);
}
}  // namespace

TwoHandInteractionController::TwoHandInteractionController(const InteractionConfig& cfg)
	: windowFrames_(cfg.twoHandWindowFrames),
	  zoomThreshold_(cfg.zoomThreshold),
	  rotateThreshold_(cfg.rotateThreshold),
	  panThreshold_(cfg.panThreshold),
	  graceFrames_(cfg.graceFrames) {
	if (windowFrames_ < defaults::kMinFramesForDelta) {
		throw std::runtime_error("window_frames must be >= "
			+ std::to_string(defaults::kMinFramesForDelta) + ", got "
			+ std::to_string(windowFrames_));
	}
	if (zoomThreshold_ <= kIdleValue) {
		throw std::runtime_error("zoom_threshold must be positive, got "
			+ std::to_string(zoomThreshold_));
	}
	if (rotateThreshold_ <= kIdleValue) {
		throw std::runtime_error("rotate_threshold must be positive, got "
			+ std::to_string(rotateThreshold_));
	}
	if (panThreshold_ <= kIdleValue) {
		throw std::runtime_error("pan_threshold must be positive, got "
			+ std::to_string(panThreshold_));
	}
	if (graceFrames_ < 0) {
		throw std::runtime_error("grace_frames must be >= 0, got " + std::to_string(graceFrames_));
	}
}

void TwoHandInteractionController::reset() {
	distances_.clear();
	angles_.clear();
	midpoints_.clear();
	frameSize_.reset();
	missStreak_ = 0;
}

tl::expected<void, std::string> TwoHandInteractionController::update(
	const std::optional<HandSide>& left, const std::optional<HandSide>& right, int frameWidth,
	int frameHeight) {
	if (frameWidth < defaults::kMinFrameDimension || frameHeight < defaults::kMinFrameDimension) {
		return tl::unexpected<std::string>("frame dimensions must be >= "
			+ std::to_string(defaults::kMinFrameDimension) + ", got ("
			+ std::to_string(frameWidth) + ", " + std::to_string(frameHeight) + ")");
	}
	frameSize_ = std::array<int, 2>{frameWidth, frameHeight};

	if (!left.has_value() || !right.has_value() || !left->isPinching || !right->isPinching) {
		++missStreak_;
		if (missStreak_ > graceFrames_) {
			distances_.clear();
			angles_.clear();
			midpoints_.clear();
		}
		return {};
	}

	missStreak_ = 0;
	const std::array<double, 2>& leftPoint = left->pinchPoint;
	const std::array<double, 2>& rightPoint = right->pinchPoint;
	const double deltaX = rightPoint[0] - leftPoint[0];  // right-minus-left inter-hand vector
	const double deltaY = rightPoint[1] - leftPoint[1];

	distances_.push_back(std::sqrt(deltaX * deltaX + deltaY * deltaY));
	while (static_cast<int>(distances_.size()) > windowFrames_) {
		distances_.pop_front();
	}
	angles_.push_back(std::atan2(deltaY, deltaX));
	while (static_cast<int>(angles_.size()) > windowFrames_) {
		angles_.pop_front();
	}
	midpoints_.push_back({(leftPoint[0] + rightPoint[0]) / kMidpointDivisor,
		(leftPoint[1] + rightPoint[1]) / kMidpointDivisor});
	while (static_cast<int>(midpoints_.size()) > windowFrames_) {
		midpoints_.pop_front();
	}
	return {};
}

InteractionResult TwoHandInteractionController::detect() {
	if (static_cast<int>(distances_.size()) < defaults::kMinFramesForDelta
		|| !frameSize_.has_value()) {
		return InteractionResult{std::string(defaults::kInteractionNone), kIdleValue};
	}
	const double diagonal = geometry::frameDiagonal(frameSize_->at(0), frameSize_->at(1));

	// --- _detect_zoom: net change in inter-hand distance over the window (diagonal-normalized). ---
	{
		const double delta = netChangeOverWindow(distances_) / diagonal;
		if (std::abs(delta) >= zoomThreshold_) {
			const std::string_view name = (delta > kIdleValue) ? kZoomIn : kZoomOut;
			return InteractionResult{std::string(name), std::abs(delta)};
		}
	}

	// --- _detect_rotate: raw angles.back() - angles.front() wrapped to (-pi, pi]. --- //
	{
		const double raw = angles_.back() - angles_.front();
		const double delta = std::atan2(std::sin(raw), std::cos(raw));
		if (std::abs(delta) >= rotateThreshold_) {
			const std::string_view name = (delta > kIdleValue) ? kRotateCw : kRotateCcw;
			return InteractionResult{std::string(name), std::abs(delta)};
		}
	}

	// --- _detect_pan: net midpoint translation over the window (diagonal-normalized). --- //
	{
		std::deque<double> xs;
		std::deque<double> ys;
		for (const std::array<double, 2>& point : midpoints_) {
			xs.push_back(point[0]);
			ys.push_back(point[1]);
		}
		const double netX = netChangeOverWindow(xs);
		const double netY = netChangeOverWindow(ys);
		const double magnitude = std::hypot(netX, netY) / diagonal;
		if (magnitude >= panThreshold_) {
			return InteractionResult{std::string(kPan), magnitude};
		}
	}

	return InteractionResult{std::string(defaults::kInteractionNone), kIdleValue};
}

}  // namespace omniedge
