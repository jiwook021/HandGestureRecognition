// Implementation of ImagePreprocessor — C++ port of preprocess_crop in src/inference/infer_server.py.
// CPU OpenCV is intentional for kCropSize x kCropSize crops (documented deviation).

#include "image_preprocessor.h"

#include <cstddef>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "runtime_defaults.h"

namespace omniedge {

tl::expected<cv::Mat, std::string> ImagePreprocessor::decodeJpeg(
	const std::vector<std::uint8_t>& jpegBytes) const {
	cv::Mat decoded = cv::imdecode(jpegBytes, cv::IMREAD_COLOR);
	if (decoded.empty()) {
		return tl::unexpected<std::string>("failed to decode JPEG crop (cv::imdecode returned empty)");
	}
	return decoded;
}

tl::expected<std::vector<float>, std::string> ImagePreprocessor::toChwRgb(
	const cv::Mat& cropBgr) const {
	if (cropBgr.rows != defaults::kCropSize || cropBgr.cols != defaults::kCropSize) {
		return tl::unexpected<std::string>(
			"crop must be " + std::to_string(defaults::kCropSize) + "x" +
			std::to_string(defaults::kCropSize) + "; got " + std::to_string(cropBgr.rows) + "x" +
			std::to_string(cropBgr.cols));
	}
	if (cropBgr.channels() != defaults::kRgbChannels) {
		return tl::unexpected<std::string>(
			"crop must have " + std::to_string(defaults::kRgbChannels) + " channels; got " +
			std::to_string(cropBgr.channels()));
	}

	cv::Mat cropRgb;
	cv::cvtColor(cropBgr, cropRgb, cv::COLOR_BGR2RGB);

	// Channel-major (CHW) contiguous float buffer normalized to [0, 1].
	const std::size_t plane = static_cast<std::size_t>(defaults::kCropSize) * defaults::kCropSize;
	std::vector<float> chw(static_cast<std::size_t>(defaults::kRgbChannels) * plane);

	for (int row = 0; row < defaults::kCropSize; ++row) {
		const std::uint8_t* pixelRow = cropRgb.ptr<std::uint8_t>(row);
		for (int col = 0; col < defaults::kCropSize; ++col) {
			const std::size_t hwIndex =
				static_cast<std::size_t>(row) * defaults::kCropSize + static_cast<std::size_t>(col);
			for (int channel = 0; channel < defaults::kRgbChannels; ++channel) {
				const std::uint8_t value =
					pixelRow[static_cast<std::size_t>(col) * defaults::kRgbChannels + channel];
				chw[static_cast<std::size_t>(channel) * plane + hwIndex] =
					static_cast<float>(value) / defaults::kPixelMax;
			}
		}
	}

	return chw;
}

}  // namespace omniedge
