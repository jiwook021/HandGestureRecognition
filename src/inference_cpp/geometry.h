#pragma once

// Pure geometry/math helpers shared by the interaction detectors and HandStateManager. Ports of
// the helper functions in infer_server.py (keypoints_xy_from_flat, _frame_space_pinch_point,
// _frame_space_keypoints) plus softmax. Crop-relative coords are [0,1]; frame-space coords are
// full-frame pixels obtained by mapping through the crop box.

#include <array>
#include <vector>

namespace omniedge::geometry {

// Extract the (x, y) pair of each keypoint from a flat [kNumKeypoints*coordDim] vector (drops any
// trailing z). Returns kNumKeypoints points.
[[nodiscard]] std::vector<std::array<double, 2>> keypointsXyFromFlat(
	const std::vector<float>& flatKeypoints, int coordDim);

// THUMB_TIP<->INDEX_FINGER_TIP midpoint (crop-relative) mapped to FULL-FRAME pixels via the crop
// box: fx = cropLeft + mx*(cropRight-cropLeft), fy = cropTop + my*(cropBottom-cropTop).
[[nodiscard]] std::array<double, 2> frameSpacePinchPoint(
	const std::vector<std::array<double, 2>>& keypointsXy, int cropLeft, int cropTop, int cropRight,
	int cropBottom);

// Map ALL crop-relative (x, y) keypoints to full-frame pixels through the crop box.
[[nodiscard]] std::vector<std::array<double, 2>> frameSpaceKeypoints(
	const std::vector<std::array<double, 2>>& keypointsXy, int cropLeft, int cropTop, int cropRight,
	int cropBottom);

// Frame diagonal sqrt(W^2 + H^2) for resolution-independent magnitude normalization.
[[nodiscard]] double frameDiagonal(int frameWidth, int frameHeight);

// Numerically stable softmax over a logit vector.
[[nodiscard]] std::vector<float> softmax(const std::vector<float>& logits);

}  // namespace omniedge::geometry
