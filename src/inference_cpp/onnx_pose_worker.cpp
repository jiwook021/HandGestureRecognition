// Implementation of OnnxPoseWorker — C++ port of PoseWorker.infer / _build_clip / _unmirror
// in src/inference/infer_server.py. The ONLY place the left-hand crop mirror happens.

#include "onnx_pose_worker.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <opencv2/core.hpp>

#include <spdlog/spdlog.h>

#include "runtime_defaults.h"

namespace omniedge {

void OnnxPoseWorker::initialize(const Config& config) {
	useCuda_ = config.useCuda;
	coordDim_ = config.coordDim;
	seqLen_ = config.seqLen;

	session_.initialize(config.poseOnnxPath, useCuda_);

	// Rank-detect temporal mode (rank 5 = [B, T, C, S, S]) unless the config forces it.
	const std::size_t inputRank = session_.inputRank(0);
	if (config.temporalOverride.has_value()) {
		temporal_ = config.temporalOverride.value();
	} else {
		temporal_ = inputRank == defaults::kTemporalInputRank;
	}

	if (inputRank != defaults::kCnnInputRank && inputRank != defaults::kTemporalInputRank) {
		throw std::runtime_error(
			"unexpected pose model input rank " + std::to_string(inputRank) + "; expected " +
			std::to_string(defaults::kCnnInputRank) + " (CNN) or " +
			std::to_string(defaults::kTemporalInputRank) + " (temporal)");
	}

	// Resolve I/O names AFTER temporal detection: the default differs by mode.
	if (config.poseInputName.has_value()) {
		inputName_ = config.poseInputName.value();
	} else {
		std::string queried = session_.inputName(0);
		if (queried.empty()) {
			queried = std::string(
				temporal_ ? defaults::kOnnxInputNameTemporal : defaults::kOnnxInputNameCnn);
		}
		inputName_ = queried;
	}

	if (config.poseOutputName.has_value()) {
		outputName_ = config.poseOutputName.value();
	} else {
		std::string queried = session_.outputName(0);
		if (queried.empty()) {
			queried = std::string(defaults::kOnnxOutputName);
		}
		outputName_ = queried;
	}

	spdlog::info(
		"pose model loaded: {}, input '{}' rank {}, output '{}', seq_len {}, coord_dim {}",
		temporal_ ? "temporal" : "cnn", inputName_, inputRank, outputName_, seqLen_, coordDim_);
}

tl::expected<std::vector<float>, std::string> OnnxPoseWorker::runInference(const PoseInput& input) {
	const bool isLeft = input.handedness == Handedness::kLeft;

	// Mirror a left crop horizontally so it looks like a right hand to the right-hand-only model.
	cv::Mat orientedCrop;
	if (isLeft) {
		cv::flip(input.cropBgr, orientedCrop, 1);
	} else {
		orientedCrop = input.cropBgr;
	}

	tl::expected<std::vector<float>, std::string> preprocessed = preprocessor_.toChwRgb(orientedCrop);
	if (!preprocessed.has_value()) {
		return tl::unexpected<std::string>(preprocessed.error());
	}
	const std::vector<float>& cropChw = preprocessed.value();

	std::vector<float> modelInput;
	std::vector<std::int64_t> shape;
	const std::int64_t cropSize = defaults::kCropSize;
	const std::int64_t channels = defaults::kRgbChannels;

	if (temporal_) {
		// Maintain this real hand's clip window of preprocessed CHW frames, left-pad to seqLen_.
		std::deque<std::vector<float>>& window = isLeft ? leftClip_ : rightClip_;
		window.push_back(cropChw);
		while (static_cast<int>(window.size()) > seqLen_) {
			window.pop_front();
		}

		std::vector<const std::vector<float>*> frames;
		frames.reserve(static_cast<std::size_t>(seqLen_));
		const int padCount = seqLen_ - static_cast<int>(window.size());
		for (int i = 0; i < padCount; ++i) {
			frames.push_back(&window.front());  // left-pad by repeating the earliest frame
		}
		for (const std::vector<float>& frame : window) {
			frames.push_back(&frame);
		}

		modelInput.reserve(static_cast<std::size_t>(seqLen_) * cropChw.size());
		for (const std::vector<float>* frame : frames) {
			modelInput.insert(modelInput.end(), frame->begin(), frame->end());
		}
		shape = {1, seqLen_, channels, cropSize, cropSize};
	} else {
		modelInput = cropChw;
		shape = {1, channels, cropSize, cropSize};
	}

	tl::expected<std::vector<float>, std::string> output =
		session_.runSingleInput(inputName_, outputName_, modelInput.data(), shape);
	if (!output.has_value()) {
		return tl::unexpected<std::string>(output.error());
	}
	const std::vector<float>& raw = output.value();

	// postprocess_keypoints: both CNN [1,21,D] and temporal [1,T,21,D] are row-major, so the
	// last emitted frame's keypoints are the trailing kNumKeypoints*coordDim floats.
	const std::size_t frameLength =
		static_cast<std::size_t>(defaults::kNumKeypoints) * static_cast<std::size_t>(coordDim_);
	if (frameLength == 0 || raw.size() < frameLength || raw.size() % frameLength != 0) {
		return tl::unexpected<std::string>(
			"pose output of size " + std::to_string(raw.size()) +
			" cannot reduce to kNumKeypoints*coordDim (" + std::to_string(frameLength) + ")");
	}

	std::vector<float> keypoints(raw.end() - static_cast<std::ptrdiff_t>(frameLength), raw.end());

	// Un-mirror x only for left hands: x -> kMirrorOrigin - x at each coordDim stride.
	if (isLeft) {
		for (std::size_t index = 0; index < keypoints.size();
			 index += static_cast<std::size_t>(coordDim_)) {
			keypoints[index] = static_cast<float>(defaults::kMirrorOrigin) - keypoints[index];
		}
	}

	return keypoints;
}

void OnnxPoseWorker::stop() {
	// Release the session (move-assign a fresh instance) and clear per-hand clip windows.
	session_ = OnnxSession{};
	leftClip_.clear();
	rightClip_.clear();
}

}  // namespace omniedge
