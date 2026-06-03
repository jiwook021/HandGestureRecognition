// Tests for KeypointSmoother / OneEuroFilter (smoothing.h): first sample passes through unchanged,
// a constant noisy signal converges with reduced variance, and reset() clears the filter history.

#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "runtime_defaults.h"
#include "smoothing.h"

namespace {

using omniedge::KeypointSmoother;
using omniedge::OneEuroFilter;
namespace defaults = omniedge::defaults;

constexpr double kFrameRate = 30.0;          // dt = 1/30 s -> strong smoothing at default beta
constexpr double kSignalValue = 0.5;
constexpr double kNoiseStdDev = 0.05;
constexpr int kSampleCount = 200;
constexpr int kSteadyStateStart = 100;       // measure variance on the converged tail only

double variance(const std::vector<double>& values) {
	double mean = 0.0;
	for (const double value : values) {
		mean += value;
	}
	mean /= static_cast<double>(values.size());
	double sum = 0.0;
	for (const double value : values) {
		const double diff = value - mean;
		sum += diff * diff;
	}
	return sum / static_cast<double>(values.size());
}

TEST(OneEuroFilter, FirstSamplePassesThroughUnchanged) {
	OneEuroFilter filter(defaults::kSmoothMinCutoff, defaults::kSmoothBeta, defaults::kSmoothDCutoff);
	EXPECT_DOUBLE_EQ(filter.filter(kSignalValue, 0.0), kSignalValue);
}

TEST(OneEuroFilter, ResetRestoresPassthrough) {
	OneEuroFilter filter(defaults::kSmoothMinCutoff, defaults::kSmoothBeta, defaults::kSmoothDCutoff);
	(void)filter.filter(kSignalValue, 0.0);
	(void)filter.filter(kSignalValue + kNoiseStdDev, 1.0 / kFrameRate);
	filter.reset();
	EXPECT_DOUBLE_EQ(filter.filter(kSignalValue, 0.0), kSignalValue);
}

TEST(OneEuroFilter, BadParametersThrow) {
	EXPECT_THROW(OneEuroFilter(0.0, defaults::kSmoothBeta, defaults::kSmoothDCutoff),
		std::runtime_error);
	EXPECT_THROW(OneEuroFilter(defaults::kSmoothMinCutoff, -1.0, defaults::kSmoothDCutoff),
		std::runtime_error);
	EXPECT_THROW(OneEuroFilter(defaults::kSmoothMinCutoff, defaults::kSmoothBeta, 0.0),
		std::runtime_error);
}

TEST(KeypointSmoother, ConstantNoisySignalConvergesWithReducedVariance) {
	KeypointSmoother smoother(defaults::kNumKeypoints, defaults::kDefaultCoordDim,
		defaults::kSmoothMinCutoff, defaults::kSmoothBeta);

	std::mt19937 rng(12345U);  // seeded -> deterministic
	std::normal_distribution<double> noise(0.0, kNoiseStdDev);

	const std::size_t channels = static_cast<std::size_t>(defaults::kNumKeypoints)
		* static_cast<std::size_t>(defaults::kDefaultCoordDim);
	std::vector<double> rawChannel0;
	std::vector<double> smoothedChannel0;

	for (int i = 0; i < kSampleCount; ++i) {
		std::vector<float> raw(channels);
		for (std::size_t c = 0; c < channels; ++c) {
			raw[c] = static_cast<float>(kSignalValue + noise(rng));
		}
		const double timestamp = static_cast<double>(i) / kFrameRate;
		const std::vector<float> smoothed = smoother.smooth(raw, timestamp);
		ASSERT_EQ(smoothed.size(), channels);
		if (i >= kSteadyStateStart) {
			rawChannel0.push_back(static_cast<double>(raw[0]));
			smoothedChannel0.push_back(static_cast<double>(smoothed[0]));
		}
	}

	const double rawVar = variance(rawChannel0);
	const double smoothedVar = variance(smoothedChannel0);
	EXPECT_LT(smoothedVar, rawVar);  // the filter cut jitter
}

TEST(KeypointSmoother, FirstFlatSamplePassesThrough) {
	KeypointSmoother smoother(defaults::kNumKeypoints, defaults::kDefaultCoordDim,
		defaults::kSmoothMinCutoff, defaults::kSmoothBeta);
	const std::size_t channels = static_cast<std::size_t>(defaults::kNumKeypoints)
		* static_cast<std::size_t>(defaults::kDefaultCoordDim);
	const std::vector<float> input(channels, static_cast<float>(kSignalValue));
	const std::vector<float> output = smoother.smooth(input, 0.0);
	ASSERT_EQ(output.size(), channels);
	for (const float value : output) {
		EXPECT_FLOAT_EQ(value, static_cast<float>(kSignalValue));
	}
}

}  // namespace
