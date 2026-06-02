#pragma once

// Decode the 5-part crop wire message (C++ counterpart of decode_crop_message in
// hand_localizer.py): [ts !d, confidence !d, geometry !6i, handedness(utf8), jpeg bytes], all
// multi-byte fields big-endian. geometry int32 order: left, top, right, bottom, frame_width,
// frame_height. Returns an error string (not a throw) on a malformed message — it's an expected
// runtime condition on a hot path.

#include <vector>

#include <zmq.hpp>
#include <tl/expected.hpp>

#include "types.h"

namespace omniedge {

[[nodiscard]] tl::expected<CropMessage, std::string> decodeCropMessage(
	const std::vector<zmq::message_t>& parts);

}  // namespace omniedge
