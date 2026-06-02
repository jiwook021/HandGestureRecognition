#pragma once

// Pinned pose-inference worker (skill SKILL.md authoritative API). Owns the pose ONNX session,
// rank-detects CNN (rank 4) vs temporal (rank 5), and is the ONLY place the left-hand mirror
// happens: a LEFT crop is flipped horizontally before Run and predicted x are un-mirrored
// (x -> kMirrorOrigin - x) after, so all downstream consumers see true-hand coordinates.
// Per-hand temporal clip windows (temporal models) are keyed by REAL handedness.

#include <array>
#include <cstddef>
#include <deque>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <tl/expected.hpp>

#include "config.h"
#include "image_preprocessor.h"
#include "onnx_session.h"
#include "types.h"

namespace omniedge {

class OnnxPoseWorker {
public:
	OnnxPoseWorker() = default;

	// Loads the pose model, resolves I/O names (Config override else queried, fallback
	// defaults::kOnnxInputNameCnn/Temporal + kOnnxOutputName), and rank-detects temporal mode.
	// Throws std::runtime_error on a bad model/config.
	void initialize(const Config& config);

	// Decode is the caller's job (InferenceWorker decodes once and shares the crop). Returns
	// kNumKeypoints*coordDim() flat keypoints in the hand's TRUE (un-mirrored) normalized space,
	// or an error string on a runtime failure.
	[[nodiscard]] tl::expected<std::vector<float>, std::string> runInference(const PoseInput& input);

	// Prompt session release. The crop-poll PAIR-socket wakeup lives in CropSubscriber, not here.
	void stop();

	[[nodiscard]] bool isTemporal() const { return temporal_; }
	[[nodiscard]] int coordDim() const { return coordDim_; }

private:
	OnnxSession session_;
	ImagePreprocessor preprocessor_;
	std::string inputName_;
	std::string outputName_;
	bool temporal_ = false;
	int coordDim_ = defaults::kDefaultCoordDim;
	int seqLen_ = defaults::kDefaultSeqLen;
	bool useCuda_ = true;
	// Per-real-hand clip windows of preprocessed CHW frames (temporal models only). //
	std::deque<std::vector<float>> leftClip_;
	std::deque<std::vector<float>> rightClip_;
};

}  // namespace omniedge
