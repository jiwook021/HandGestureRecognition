#pragma once

// One-Euro adaptive low-pass smoothing (Casiez et al. 2012). Direct port of
// src/interaction/smoothing.py: cuts per-keypoint jitter before gesture/interaction. One
// KeypointSmoother per real hand; disabled when Config.enableSmoothing is false.

#include <vector>

namespace omniedge {

// Scalar 1-euro filter. First filter() call returns the value unchanged (no history).
class OneEuroFilter {
public:
	OneEuroFilter(double minCutoff, double beta, double dCutoff);  // ctor validates > 0 / >= 0
	void reset();
	[[nodiscard]] double filter(double value, double timestamp);

private:
	[[nodiscard]] static double smoothingFactor(double timeDelta, double cutoff);

	double minCutoff_;
	double beta_;
	double dCutoff_;
	bool hasPrev_ = false;
	double valuePrev_ = 0.0;
	double derivativePrev_ = 0.0;
	double timestampPrev_ = 0.0;
};

// Applies an independent OneEuroFilter to each of numKeypoints*coordDim flat coordinates.
class KeypointSmoother {
public:
	KeypointSmoother(int numKeypoints, int coordDim, double minCutoff, double beta);
	void reset();
	// Smooths a flat [numKeypoints*coordDim] keypoint vector in place-equivalent (returns a copy
	// of the same length). `timestamp` in seconds drives the adaptive cutoff.
	[[nodiscard]] std::vector<float> smooth(const std::vector<float>& flatKeypoints,
		double timestamp);

private:
	int numChannels_;
	std::vector<OneEuroFilter> filters_;
};

}  // namespace omniedge
