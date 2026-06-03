// Single-threaded owner of all per-hand state + the shared two-hand controller. Reproduces the
// per-crop pipeline order of PoseWorker._process_crop_message in infer_server.py. See
// hand_state_manager.h for the contract.

#include "hand_state_manager.h"

#include <stdexcept>
#include <string>
#include <utility>

#include <spdlog/spdlog.h>

#include "geometry.h"
#include "runtime_defaults.h"

namespace omniedge {

void HandStateManager::initialize(const Config& config) {
	config_ = config;
	coordDim_ = config.coordDim;
	enableSmoothing_ = config.enableSmoothing;
	enableInteraction_ = config.enableInteraction;

	if (coordDim_ < defaults::kMinCoordDim || coordDim_ > defaults::kMaxCoordDim) {
		throw std::runtime_error("coord_dim must be in [" + std::to_string(defaults::kMinCoordDim)
			+ ", " + std::to_string(defaults::kMaxCoordDim) + "]; got " + std::to_string(coordDim_));
	}

	leftSmoother_.reset();
	rightSmoother_.reset();
	leftDetector_.reset();
	rightDetector_.reset();
	twoHandController_.reset();

	if (enableSmoothing_) {
		leftSmoother_.emplace(defaults::kNumKeypoints, coordDim_, config.smoothMinCutoff,
			config.smoothBeta);
		rightSmoother_.emplace(defaults::kNumKeypoints, coordDim_, config.smoothMinCutoff,
			config.smoothBeta);
	}
	if (enableInteraction_) {
		leftDetector_.emplace(config.interaction);
		rightDetector_.emplace(config.interaction);
		twoHandController_.emplace(config.interaction);
	}

	leftObs_ = HandObservation{};
	rightObs_ = HandObservation{};
}

void HandStateManager::reset() {
	if (leftSmoother_.has_value()) {
		leftSmoother_->reset();
	}
	if (rightSmoother_.has_value()) {
		rightSmoother_->reset();
	}
	if (leftDetector_.has_value()) {
		leftDetector_->reset();
	}
	if (rightDetector_.has_value()) {
		rightDetector_->reset();
	}
	if (twoHandController_.has_value()) {
		twoHandController_->reset();
	}
	leftObs_ = HandObservation{};
	rightObs_ = HandObservation{};
}

KeypointSmoother& HandStateManager::smootherFor(Handedness handedness) {
	return (handedness == Handedness::kLeft) ? leftSmoother_.value() : rightSmoother_.value();
}

SingleHandInteractionDetector& HandStateManager::detectorFor(Handedness handedness) {
	return (handedness == Handedness::kLeft) ? leftDetector_.value() : rightDetector_.value();
}

HandStateManager::HandObservation& HandStateManager::observationFor(Handedness handedness) {
	return (handedness == Handedness::kLeft) ? leftObs_ : rightObs_;
}

tl::expected<HandPipelineOutput, std::string> HandStateManager::processHand(
	const CropMessage& message, std::vector<float> poseKeypoints, GestureClassifier& gesture,
	DynamicGestureRecognizer& dynamic, TwoHandModel& twoHandModel, const cv::Mat& cropBgr) {
	HandPipelineOutput output;
	const Handedness hand = message.handedness;

	// (1) Per-hand One-Euro temporal smoothing of the flat keypoints BEFORE anything downstream.
	const std::size_t expectedLength = static_cast<std::size_t>(defaults::kNumKeypoints)
		* static_cast<std::size_t>(coordDim_);
	if (poseKeypoints.size() != expectedLength) {
		return tl::unexpected<std::string>("poseKeypoints must have length "
			+ std::to_string(expectedLength) + "; got " + std::to_string(poseKeypoints.size()));
	}
	if (enableSmoothing_) {
		try {
			poseKeypoints = smootherFor(hand).smooth(poseKeypoints, message.ts);
		} catch (const std::exception& exc) {
			return tl::unexpected<std::string>(std::string("smoothing failed: ") + exc.what());
		}
	}
	output.keypoints = poseKeypoints;

	// (2) Crop-relative (x, y) keypoints (drops trailing z).
	std::vector<std::array<double, 2>> keypointsXy;
	try {
		keypointsXy = geometry::keypointsXyFromFlat(poseKeypoints, coordDim_);
	} catch (const std::exception& exc) {
		return tl::unexpected<std::string>(std::string("keypointsXyFromFlat failed: ")
			+ exc.what());
	}

	// (3) Frame-space pinch point + all frame-space keypoints from the crop box.
	const std::array<double, 2> pinchPointFrame = geometry::frameSpacePinchPoint(keypointsXy,
		message.cropLeft, message.cropTop, message.cropRight, message.cropBottom);
	const std::vector<std::array<double, 2>> keypointsFrame = geometry::frameSpaceKeypoints(
		keypointsXy, message.cropLeft, message.cropTop, message.cropRight, message.cropBottom);

	// (4) Static gesture classification on the decoded crop. A recognizer error is SWALLOWED
	// (matching infer_server.py's _run_static_gesture): the keypoints still ship and only the
	// gesture field is omitted, so a transient classifier hiccup never drops the skeleton.
	{
		const tl::expected<ClassifierResult, std::string> result = gesture.classify(cropBgr);
		if (result.has_value()) {
			output.staticGesture = result.value();
		} else {
			spdlog::warn("static gesture failed (keypoints kept): {}", result.error());
		}
	}

	// (5) Dynamic gesture recognition on the crop-relative (x, y) window. Errors swallowed as above.
	{
		const tl::expected<ClassifierResult, std::string> result =
			dynamic.recognize(keypointsXy, hand);
		if (result.has_value()) {
			output.dynamicGesture = result.value();
		} else {
			spdlog::warn("dynamic gesture failed (keypoints kept): {}", result.error());
		}
	}

	// (6) Single-hand frame-space interaction detector (gated on enableInteraction_). The detector's
	// is-pinching flag is read AFTER addFrame for the two-hand step below.
	bool isPinching = false;
	if (enableInteraction_) {
		SingleHandInteractionDetector& detector = detectorFor(hand);
		const tl::expected<void, std::string> added = detector.addFrame(keypointsXy,
			pinchPointFrame, message.frameWidth, message.frameHeight);
		if (added.has_value()) {
			const InteractionResult single = detector.detect();
			if (single.name != defaults::kInteractionNone) {
				output.singleHandInteraction = single;
			}
			isPinching = detector.isPinching();
		} else {
			// Swallowed (keypoints kept), matching _run_interaction in infer_server.py.
			spdlog::warn("single-hand interaction failed (keypoints kept): {}", added.error());
		}
	}

	// (7) Two-hand fusion (gated on enableInteraction_): record THIS hand's observation, then fuse
	// only when the OTHER hand already has an observation at the SAME timestamp.
	if (enableInteraction_) {
		HandObservation& thisObs = observationFor(hand);
		thisObs.valid = true;
		thisObs.ts = message.ts;
		thisObs.pinchPointFrame = pinchPointFrame;
		thisObs.isPinching = isPinching;
		thisObs.frameKeypoints = keypointsFrame;

		const Handedness other = (hand == Handedness::kRight) ? Handedness::kLeft
															   : Handedness::kRight;
		const HandObservation& otherObs = observationFor(other);
		if (otherObs.valid && otherObs.ts == message.ts) {
			// DEFAULT_HANDEDNESS == "Right": this==Right => left=other, right=this.
			const bool thisIsRight = (hand == Handedness::kRight);
			const std::vector<std::array<double, 2>>& leftKpts =
				thisIsRight ? otherObs.frameKeypoints : keypointsFrame;
			const std::vector<std::array<double, 2>>& rightKpts =
				thisIsRight ? keypointsFrame : otherObs.frameKeypoints;

			if (twoHandModel.enabled()) {
				const tl::expected<ClassifierResult, std::string> result = twoHandModel.infer(
					&leftKpts, &rightKpts, message.frameWidth, message.frameHeight);
				if (result.has_value()) {
					const ClassifierResult& classified = result.value();
					if (classified.has_value()
						&& classified->first != defaults::kInteractionNone) {
						output.twoHandInteraction =
							InteractionResult{classified->first, classified->second};
					}
				} else {
					spdlog::warn("two-hand model failed (keypoints kept): {}", result.error());
				}
			} else if (twoHandController_.has_value()) {
				TwoHandInteractionController::HandSide thisSide;
				thisSide.pinchPoint = pinchPointFrame;
				thisSide.isPinching = isPinching;
				TwoHandInteractionController::HandSide otherSide;
				otherSide.pinchPoint = otherObs.pinchPointFrame;
				otherSide.isPinching = otherObs.isPinching;
				const TwoHandInteractionController::HandSide leftSide =
					thisIsRight ? otherSide : thisSide;
				const TwoHandInteractionController::HandSide rightSide =
					thisIsRight ? thisSide : otherSide;

				const tl::expected<void, std::string> updated = twoHandController_->update(
					std::optional<TwoHandInteractionController::HandSide>(leftSide),
					std::optional<TwoHandInteractionController::HandSide>(rightSide),
					message.frameWidth, message.frameHeight);
				if (updated.has_value()) {
					const InteractionResult fused = twoHandController_->detect();
					if (fused.name != defaults::kInteractionNone) {
						output.twoHandInteraction = fused;
					}
				} else {
					spdlog::warn("two-hand update failed (keypoints kept): {}", updated.error());
				}
			}
		}
	}

	return output;
}

}  // namespace omniedge
