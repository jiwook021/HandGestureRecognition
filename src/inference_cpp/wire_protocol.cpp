// Implementation of decodeCropMessage — the C++ counterpart of decode_crop_message in
// hand_localizer.py. Decodes the 5- or 6-part big-endian crop wire message into a CropMessage
// (the optional 6th part carries forwarded MediaPipe pose landmarks).
// All multi-byte numeric fields are big-endian ("!" in Python's struct format), decoded
// explicitly via be64toh / be32toh so this is independent of host byte order.

#include "wire_protocol.h"

#include <endian.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "runtime_defaults.h"
#include "types.h"

namespace omniedge {

namespace {

// Read a big-endian IEEE-754 double from an 8-byte ZMQ frame (struct "!d").
double decodeBigEndianDouble(const zmq::message_t& part) {
	std::uint64_t networkBits = 0;
	std::memcpy(&networkBits, part.data(), defaults::kDoubleByteCount);
	const std::uint64_t hostBits = be64toh(networkBits);
	double value = 0.0;
	std::memcpy(&value, &hostBits, defaults::kDoubleByteCount);
	return value;
}

// Read a big-endian signed int32 at byte offset `index` within a geometry frame (struct "!6i").
std::int32_t decodeBigEndianInt32(const zmq::message_t& part, std::size_t index) {
	std::uint32_t networkBits = 0;
	const auto* bytes = static_cast<const std::uint8_t*>(part.data());
	std::memcpy(&networkBits, bytes + index * defaults::kInt32ByteCount, defaults::kInt32ByteCount);
	const std::uint32_t hostBits = be32toh(networkBits);
	std::int32_t value = 0;
	std::memcpy(&value, &hostBits, defaults::kInt32ByteCount);
	return value;
}

// Read the i-th big-endian IEEE-754 float32 from a landmarks frame (struct "!42f").
float decodeBigEndianFloat(const zmq::message_t& part, std::size_t index) {
	std::uint32_t networkBits = 0;
	const auto* bytes = static_cast<const std::uint8_t*>(part.data());
	std::memcpy(&networkBits, bytes + index * defaults::kFloatByteCount, defaults::kFloatByteCount);
	const std::uint32_t hostBits = be32toh(networkBits);
	float value = 0.0F;
	std::memcpy(&value, &hostBits, defaults::kFloatByteCount);
	return value;
}

}  // namespace

tl::expected<CropMessage, std::string> decodeCropMessage(
	const std::vector<zmq::message_t>& parts) {
	if (parts.size() != defaults::kCropMessagePartCount &&
		parts.size() != defaults::kCropMessagePartCountWithPose) {
		return tl::unexpected(
			"crop message must have " + std::to_string(defaults::kCropMessagePartCount) +
			" or " + std::to_string(defaults::kCropMessagePartCountWithPose) + " parts, got " +
			std::to_string(parts.size()));
	}

	const zmq::message_t& timestampPart = parts[0];
	const zmq::message_t& confidencePart = parts[1];
	const zmq::message_t& geometryPart = parts[2];
	const zmq::message_t& handednessPart = parts[3];
	const zmq::message_t& jpegPart = parts[4];

	if (timestampPart.size() != defaults::kDoubleByteCount) {
		return tl::unexpected("malformed crop timestamp field: expected " +
			std::to_string(defaults::kDoubleByteCount) + " bytes, got " +
			std::to_string(timestampPart.size()));
	}
	if (confidencePart.size() != defaults::kDoubleByteCount) {
		return tl::unexpected("malformed crop confidence field: expected " +
			std::to_string(defaults::kDoubleByteCount) + " bytes, got " +
			std::to_string(confidencePart.size()));
	}
	constexpr std::size_t kGeometryByteCount = defaults::kGeometryFieldCount * defaults::kInt32ByteCount;
	if (geometryPart.size() != kGeometryByteCount) {
		return tl::unexpected("malformed crop geometry field: expected " +
			std::to_string(kGeometryByteCount) + " bytes, got " +
			std::to_string(geometryPart.size()));
	}

	const std::string handedness(
		static_cast<const char*>(handednessPart.data()), handednessPart.size());

	CropMessage message;
	if (handedness == defaults::kHandednessRight) {
		message.handedness = Handedness::kRight;
	} else if (handedness == defaults::kHandednessLeft) {
		message.handedness = Handedness::kLeft;
	} else {
		return tl::unexpected("unknown handedness wire string: '" + handedness + "'");
	}

	message.ts = decodeBigEndianDouble(timestampPart);
	message.confidence = decodeBigEndianDouble(confidencePart);

	// geometry int32 order: left, top, right, bottom, frame_width, frame_height.
	message.cropLeft = decodeBigEndianInt32(geometryPart, 0);
	message.cropTop = decodeBigEndianInt32(geometryPart, 1);
	message.cropRight = decodeBigEndianInt32(geometryPart, 2);
	message.cropBottom = decodeBigEndianInt32(geometryPart, 3);
	message.frameWidth = decodeBigEndianInt32(geometryPart, 4);
	message.frameHeight = decodeBigEndianInt32(geometryPart, 5);

	const auto* jpegData = static_cast<const std::uint8_t*>(jpegPart.data());
	message.jpegBytes.assign(jpegData, jpegData + jpegPart.size());

	// OPTIONAL 6th part: forwarded MediaPipe pose landmarks (crop-relative 21*2 big-endian float32).
	if (parts.size() == defaults::kCropMessagePartCountWithPose) {
		const zmq::message_t& landmarksPart = parts[5];
		if (landmarksPart.size() != defaults::kPoseLandmarkByteCount) {
			return tl::unexpected("malformed pose-landmarks field: expected " +
				std::to_string(defaults::kPoseLandmarkByteCount) + " bytes, got " +
				std::to_string(landmarksPart.size()));
		}
		std::vector<float> landmarks(static_cast<std::size_t>(defaults::kKeypointFeatureDim));
		for (std::size_t index = 0; index < landmarks.size(); ++index) {
			landmarks[index] = decodeBigEndianFloat(landmarksPart, index);
		}
		message.poseLandmarks = std::move(landmarks);
	}

	return message;
}

}  // namespace omniedge
