#pragma once

// Shared test-only helpers (header-only). NOT a *_test.cpp, so the CMake glob does not compile it
// as its own translation unit — it is included by the test sources that need it.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <endian.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <zmq.hpp>

#include "runtime_defaults.h"

namespace omniedge::test {

// Build a big-endian "!d" frame (matches struct.pack("!d", value) on the Python side).
[[nodiscard]] inline zmq::message_t makeDoublePart(double value) {
	std::uint64_t hostBits = 0;
	std::memcpy(&hostBits, &value, defaults::kDoubleByteCount);
	const std::uint64_t networkBits = htobe64(hostBits);
	zmq::message_t part(defaults::kDoubleByteCount);
	std::memcpy(part.data(), &networkBits, defaults::kDoubleByteCount);
	return part;
}

// Build a big-endian "!6i" geometry frame: left, top, right, bottom, frame_width, frame_height.
[[nodiscard]] inline zmq::message_t makeGeometryPart(std::int32_t left, std::int32_t top,
	std::int32_t right, std::int32_t bottom, std::int32_t frameWidth, std::int32_t frameHeight) {
	const std::array<std::int32_t, defaults::kGeometryFieldCount> fields = {
		left, top, right, bottom, frameWidth, frameHeight};
	zmq::message_t part(defaults::kGeometryFieldCount * defaults::kInt32ByteCount);
	auto* out = static_cast<std::uint8_t*>(part.data());
	for (std::size_t i = 0; i < fields.size(); ++i) {
		std::uint32_t hostBits = 0;
		std::memcpy(&hostBits, &fields[i], defaults::kInt32ByteCount);
		const std::uint32_t networkBits = htobe32(hostBits);
		std::memcpy(out + i * defaults::kInt32ByteCount, &networkBits, defaults::kInt32ByteCount);
	}
	return part;
}

[[nodiscard]] inline zmq::message_t makeStringPart(const std::string& text) {
	return zmq::message_t(text.data(), text.size());
}

[[nodiscard]] inline zmq::message_t makeBytesPart(const std::vector<std::uint8_t>& bytes) {
	return zmq::message_t(bytes.data(), bytes.size());
}

// Build the optional 6th part: big-endian "!42f" pose landmarks (matches struct.pack on Python).
[[nodiscard]] inline zmq::message_t makeLandmarksPart(const std::vector<float>& landmarks) {
	zmq::message_t part(landmarks.size() * defaults::kFloatByteCount);
	auto* out = static_cast<std::uint8_t*>(part.data());
	for (std::size_t i = 0; i < landmarks.size(); ++i) {
		std::uint32_t hostBits = 0;
		std::memcpy(&hostBits, &landmarks[i], defaults::kFloatByteCount);
		const std::uint32_t networkBits = htobe32(hostBits);
		std::memcpy(out + i * defaults::kFloatByteCount, &networkBits, defaults::kFloatByteCount);
	}
	return part;
}

// A real JPEG of a kCropSize x kCropSize x 3 BGR image (so ImagePreprocessor::decodeJpeg succeeds).
[[nodiscard]] inline std::vector<std::uint8_t> makeCropJpeg() {
	const cv::Mat crop(defaults::kCropSize, defaults::kCropSize, CV_8UC3, cv::Scalar(40, 80, 120));
	std::vector<std::uint8_t> jpeg;
	cv::imencode(".jpg", crop, jpeg);
	return jpeg;
}

}  // namespace omniedge::test
