#pragma once

// JPEG decode + crop preprocessing (C++ port of preprocess_crop in infer_server.py).
// CPU OpenCV is intentional here (crops are kCropSize x kCropSize); do NOT rewrite to a CUDA
// kernel despite cpp-coding-standards.md's GPU-fusion preference — this small-crop path is the
// documented deviation.

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>
#include <tl/expected.hpp>

namespace omniedge {

class ImagePreprocessor {
public:
	// Decode opaque JPEG bytes to a BGR cv::Mat (cv::imdecode). Error string if decode fails.
	[[nodiscard]] tl::expected<cv::Mat, std::string> decodeJpeg(
		const std::vector<std::uint8_t>& jpegBytes) const;

	// Validate the crop is kCropSize x kCropSize x kRgbChannels, convert BGR->RGB, scale by
	// 1/kPixelMax, and lay out HWC->CHW as a contiguous float32 buffer (model input order).
	[[nodiscard]] tl::expected<std::vector<float>, std::string> toChwRgb(
		const cv::Mat& cropBgr) const;
};

}  // namespace omniedge
