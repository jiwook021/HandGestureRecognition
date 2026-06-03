// One-Euro adaptive low-pass smoothing — direct port of src/interaction/smoothing.py.
// See smoothing.h for the contract.

#include "smoothing.h"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

#include "runtime_defaults.h"

namespace omniedge {

namespace {
constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr double kInitialDerivative = 0.0;

// One step of an exponential moving average: alpha * value + (1 - alpha) * previous.
[[nodiscard]] double exponentialLowpass(double alpha, double value, double previous) {
	return alpha * value + (1.0 - alpha) * previous;
}
}  // namespace

OneEuroFilter::OneEuroFilter(double minCutoff, double beta, double dCutoff)
	: minCutoff_(minCutoff), beta_(beta), dCutoff_(dCutoff) {
	if (minCutoff <= 0.0) {
		throw std::runtime_error("min_cutoff must be > 0, got " + std::to_string(minCutoff));
	}
	if (dCutoff <= 0.0) {
		throw std::runtime_error("d_cutoff must be > 0, got " + std::to_string(dCutoff));
	}
	if (beta < 0.0) {
		throw std::runtime_error("beta must be >= 0, got " + std::to_string(beta));
	}
}

void OneEuroFilter::reset() {
	hasPrev_ = false;
	valuePrev_ = 0.0;
	derivativePrev_ = 0.0;
	timestampPrev_ = 0.0;
}

double OneEuroFilter::smoothingFactor(double timeDelta, double cutoff) {
	const double tau = 1.0 / (kTwoPi * cutoff);
	return 1.0 / (1.0 + tau / timeDelta);
}

double OneEuroFilter::filter(double value, double timestamp) {
	if (!hasPrev_) {
		hasPrev_ = true;
		valuePrev_ = value;
		derivativePrev_ = kInitialDerivative;
		timestampPrev_ = timestamp;
		return value;
	}

	double timeDelta = timestamp - timestampPrev_;
	if (timeDelta < defaults::kMinTimeDelta) {
		timeDelta = defaults::kMinTimeDelta;
	}

	// 1. Raw derivative from the previously filtered value, then low-pass it.
	const double derivative = (value - valuePrev_) / timeDelta;
	const double alphaDerivative = smoothingFactor(timeDelta, dCutoff_);
	const double derivativeHat = exponentialLowpass(alphaDerivative, derivative, derivativePrev_);

	// 2. Adaptive cutoff grows with speed -> less smoothing / less lag when moving fast.
	const double cutoff = minCutoff_ + beta_ * std::abs(derivativeHat);

	// 3. Low-pass the value with the adaptive cutoff.
	const double alphaValue = smoothingFactor(timeDelta, cutoff);
	const double valueHat = exponentialLowpass(alphaValue, value, valuePrev_);

	valuePrev_ = valueHat;
	derivativePrev_ = derivativeHat;
	timestampPrev_ = timestamp;
	return valueHat;
}

KeypointSmoother::KeypointSmoother(int numKeypoints, int coordDim, double minCutoff, double beta) {
	if (numKeypoints <= 0) {
		throw std::runtime_error("num_keypoints must be > 0, got " + std::to_string(numKeypoints));
	}
	if (coordDim != defaults::kMinCoordDim && coordDim != defaults::kMaxCoordDim) {
		throw std::runtime_error("coord_dim must be " + std::to_string(defaults::kMinCoordDim)
			+ " or " + std::to_string(defaults::kMaxCoordDim) + ", got "
			+ std::to_string(coordDim));
	}
	numChannels_ = numKeypoints * coordDim;
	filters_.reserve(static_cast<std::size_t>(numChannels_));
	for (int channel = 0; channel < numChannels_; ++channel) {
		filters_.emplace_back(minCutoff, beta, defaults::kSmoothDCutoff);
	}
}

void KeypointSmoother::reset() {
	for (OneEuroFilter& oneEuro : filters_) {
		oneEuro.reset();
	}
}

std::vector<float> KeypointSmoother::smooth(const std::vector<float>& flatKeypoints,
	double timestamp) {
	if (static_cast<int>(flatKeypoints.size()) != numChannels_) {
		throw std::runtime_error("expected " + std::to_string(numChannels_)
			+ " coordinates, got " + std::to_string(flatKeypoints.size()));
	}
	std::vector<float> smoothed(flatKeypoints.size());
	for (std::size_t channel = 0; channel < filters_.size(); ++channel) {
		smoothed[channel] = static_cast<float>(
			filters_[channel].filter(static_cast<double>(flatKeypoints[channel]), timestamp));
	}
	return smoothed;
}

}  // namespace omniedge
