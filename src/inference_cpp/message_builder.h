#pragma once

// Builds the per-hand WebSocket JSON payload (port of build_keypoint_message + the _emit NaN guard
// in infer_server.py). The four required keys {keypoints, handedness, confidence, ts} are always
// present; every other field is additive and appears only when its path ran. Explicit non-finite
// guard: a non-finite REQUIRED value (any keypoint / confidence / ts) drops the whole frame
// (returns nullopt); a non-finite OPTIONAL float omits just that key. With nothing attached the
// payload is the byte-identical four-key pose-only message.

#include <optional>
#include <string>

#include "types.h"

namespace omniedge {

class MessageBuilder {
public:
	// Serialized JSON string, or nullopt when the frame must be dropped (non-finite required field).
	[[nodiscard]] std::optional<std::string> build(const CropMessage& message,
		const HandPipelineOutput& output) const;
};

}  // namespace omniedge
