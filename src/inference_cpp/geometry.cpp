// Pure geometry/math helpers — port of the helper functions in infer_server.py
// (keypoints_xy_from_flat, _frame_space_pinch_point, _frame_space_keypoints) plus softmax and the
// frame diagonal. See geometry.h for the contract.

#include "geometry.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "runtime_defaults.h"

namespace omniedge::geometry {

std::vector<std::array<double, 2>> keypointsXyFromFlat(
	const std::vector<float>& flatKeypoints, int coordDim) {
	if (coordDim < defaults::kMinCoordDim || coordDim > defaults::kMaxCoordDim) {
		throw std::runtime_error("coordDim must be in [" + std::to_string(defaults::kMinCoordDim)
			+ ", " + std::to_string(defaults::kMaxCoordDim) + "]; got "
			+ std::to_string(coordDim));
	}
	const std::size_t expectedLength = static_cast<std::size_t>(defaults::kNumKeypoints)
		* static_cast<std::size_t>(coordDim);
	if (flatKeypoints.size() != expectedLength) {
		throw std::runtime_error("keypoints must have length " + std::to_string(expectedLength)
			+ "; got " + std::to_string(flatKeypoints.size()));
	}
	std::vector<std::array<double, 2>> result;
	result.reserve(static_cast<std::size_t>(defaults::kNumKeypoints));
	for (int kp = 0; kp < defaults::kNumKeypoints; ++kp) {
		const std::size_t base = static_cast<std::size_t>(kp) * static_cast<std::size_t>(coordDim);
		result.push_back({static_cast<double>(flatKeypoints[base]),
			static_cast<double>(flatKeypoints[base + 1])});
	}
	return result;
}

std::array<double, 2> frameSpacePinchPoint(
	const std::vector<std::array<double, 2>>& keypointsXy, int cropLeft, int cropTop, int cropRight,
	int cropBottom) {
	constexpr double kMidpointDivisor = 2.0;
	const std::array<double, 2>& thumb = keypointsXy[defaults::kThumbTipIndex];
	const std::array<double, 2>& index = keypointsXy[defaults::kIndexFingerTipIndex];
	const double mx = (thumb[0] + index[0]) / kMidpointDivisor;
	const double my = (thumb[1] + index[1]) / kMidpointDivisor;
	const double frameX = static_cast<double>(cropLeft)
		+ mx * static_cast<double>(cropRight - cropLeft);
	const double frameY = static_cast<double>(cropTop)
		+ my * static_cast<double>(cropBottom - cropTop);
	return {frameX, frameY};
}

std::vector<std::array<double, 2>> frameSpaceKeypoints(
	const std::vector<std::array<double, 2>>& keypointsXy, int cropLeft, int cropTop, int cropRight,
	int cropBottom) {
	const double scaleX = static_cast<double>(cropRight - cropLeft);
	const double scaleY = static_cast<double>(cropBottom - cropTop);
	const double offsetX = static_cast<double>(cropLeft);
	const double offsetY = static_cast<double>(cropTop);
	std::vector<std::array<double, 2>> result;
	result.reserve(keypointsXy.size());
	for (const std::array<double, 2>& point : keypointsXy) {
		result.push_back({point[0] * scaleX + offsetX, point[1] * scaleY + offsetY});
	}
	return result;
}

double frameDiagonal(int frameWidth, int frameHeight) {
	if (frameWidth < defaults::kMinFrameDimension
		|| frameHeight < defaults::kMinFrameDimension) {
		throw std::runtime_error("frame dimensions must be >= "
			+ std::to_string(defaults::kMinFrameDimension) + ", got ("
			+ std::to_string(frameWidth) + ", " + std::to_string(frameHeight) + ")");
	}
	return std::hypot(static_cast<double>(frameWidth), static_cast<double>(frameHeight));
}

std::vector<float> softmax(const std::vector<float>& logits) {
	std::vector<float> result(logits.size());
	if (logits.empty()) {
		return result;
	}
	const float maxLogit = *std::max_element(logits.begin(), logits.end());
	double sum = 0.0;
	for (std::size_t i = 0; i < logits.size(); ++i) {
		const double e = std::exp(static_cast<double>(logits[i]) - static_cast<double>(maxLogit));
		result[i] = static_cast<float>(e);
		sum += e;
	}
	for (float& value : result) {
		value = static_cast<float>(static_cast<double>(value) / sum);
	}
	return result;
}

}  // namespace omniedge::geometry
