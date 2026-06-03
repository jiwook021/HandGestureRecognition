#pragma once

// Single-threaded owner of ALL per-hand state and the shared two-hand controller. Runs the full
// per-crop pipeline in the exact order of PoseWorker._process_crop_message in infer_server.py:
//   pose keypoints -> smooth -> keypointsXyFromFlat -> frame-space pinch point + keypoints
//   -> static gesture -> dynamic gesture -> single-hand interaction -> two-hand interaction.
// State is keyed by REAL handedness. Two-hand pairing fires only when the partner hand shares the
// exact same timestamp. Lives entirely on the inference thread, so nothing here is locked.

#include <array>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>
#include <tl/expected.hpp>

#include "config.h"
#include "dynamic_gesture_recognizer.h"
#include "gesture_classifier.h"
#include "single_hand_interaction_detector.h"
#include "smoothing.h"
#include "two_hand_interaction_controller.h"
#include "two_hand_model.h"
#include "types.h"

namespace omniedge {

class HandStateManager {
public:
	HandStateManager() = default;

	// Builds per-hand smoothers + single-hand detectors and the shared two-hand controller from
	// Config. Throws std::runtime_error on a bad config.
	void initialize(const Config& config);
	void reset();

	// Runs the full per-hand pipeline for one decoded crop. `poseKeypoints` is the pose model's
	// flat [kNumKeypoints*coordDim] output (already un-mirrored for the real hand). The classifier
	// references are shared, single-threaded instances owned by InferenceWorker. `cropBgr` is the
	// decoded crop reused for static gesture classification.
	[[nodiscard]] tl::expected<HandPipelineOutput, std::string> processHand(
		const CropMessage& message, std::vector<float> poseKeypoints, GestureClassifier& gesture,
		DynamicGestureRecognizer& dynamic, TwoHandModel& twoHandModel, const cv::Mat& cropBgr);

private:
	// Last frame seen for a hand, retained for two-hand pairing by timestamp.
	struct HandObservation {
		bool valid = false;
		double ts = 0.0;
		std::array<double, 2> pinchPointFrame{0.0, 0.0};
		bool isPinching = false;
		std::vector<std::array<double, 2>> frameKeypoints;
	};

	[[nodiscard]] KeypointSmoother& smootherFor(Handedness handedness);
	[[nodiscard]] SingleHandInteractionDetector& detectorFor(Handedness handedness);
	[[nodiscard]] HandObservation& observationFor(Handedness handedness);

	Config config_;
	int coordDim_ = defaults::kDefaultCoordDim;
	bool enableSmoothing_ = true;
	bool enableInteraction_ = true;

	std::optional<KeypointSmoother> leftSmoother_;
	std::optional<KeypointSmoother> rightSmoother_;
	std::optional<SingleHandInteractionDetector> leftDetector_;
	std::optional<SingleHandInteractionDetector> rightDetector_;
	std::optional<TwoHandInteractionController> twoHandController_;

	HandObservation leftObs_;
	HandObservation rightObs_;
};

}  // namespace omniedge
