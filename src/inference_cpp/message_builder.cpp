// Implementation of MessageBuilder::build — port of build_keypoint_message + the _emit non-finite
// guard in infer_server.py. Assembles the per-hand WebSocket JSON via nlohmann::json. The four
// required keys are always present; a non-finite required value (any keypoint / confidence / ts)
// drops the whole frame (nullopt); a non-finite OPTIONAL float omits just that key (its sibling
// string still ships). Frame-placement keys are always known from the crop message.

#include "message_builder.h"

#include <cmath>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "runtime_defaults.h"
#include "types.h"

namespace omniedge {

namespace {

std::string handednessToWire(Handedness handedness) {
	return handedness == Handedness::kRight
		? std::string(defaults::kHandednessRight)
		: std::string(defaults::kHandednessLeft);
}

}  // namespace

std::optional<std::string> MessageBuilder::build(
	const CropMessage& message, const HandPipelineOutput& output) const {
	// --- Finite guard on REQUIRED values: any failure drops the whole frame. --- //
	for (const float value : output.keypoints) {
		if (!std::isfinite(value)) {
			return std::nullopt;
		}
	}
	if (!std::isfinite(message.confidence) || !std::isfinite(message.ts)) {
		return std::nullopt;
	}

	nlohmann::json payload;

	// --- Four always-present required keys. --- //
	payload["keypoints"] = output.keypoints;
	payload["handedness"] = handednessToWire(message.handedness);
	payload["confidence"] = message.confidence;
	payload["ts"] = message.ts;

	// --- Optional classifier heads: present only when the path ran; a non-finite confidence --- //
	// --- omits ONLY the confidence float, the label string still ships (mirrors bad_optional). --- //
	if (output.staticGesture.has_value()) {
		payload["gesture"] = output.staticGesture->first;
		if (std::isfinite(output.staticGesture->second)) {
			payload["gesture_confidence"] = output.staticGesture->second;
		}
	}
	if (output.dynamicGesture.has_value()) {
		payload["dynamic_gesture"] = output.dynamicGesture->first;
		if (std::isfinite(output.dynamicGesture->second)) {
			payload["dynamic_gesture_confidence"] = output.dynamicGesture->second;
		}
	}

	// --- Single-hand interaction: omitted entirely for the "none" sentinel. --- //
	if (output.singleHandInteraction.has_value() &&
		output.singleHandInteraction->name != defaults::kInteractionNone) {
		payload["interaction"] = output.singleHandInteraction->name;
		if (std::isfinite(output.singleHandInteraction->value)) {
			payload["interaction_value"] = output.singleHandInteraction->value;
		}
	}

	// --- Fused two-hand interaction: omitted entirely for the "none" sentinel. --- //
	if (output.twoHandInteraction.has_value() &&
		output.twoHandInteraction->name != defaults::kInteractionNone) {
		payload["two_hand_interaction"] = output.twoHandInteraction->name;
		if (std::isfinite(output.twoHandInteraction->value)) {
			payload["two_hand_value"] = output.twoHandInteraction->value;
		}
	}

	// --- Frame placement: always known from the crop message (the live worker always passes --- //
	// --- crop_box + frame size). int32 values — no finite guard. --- //
	payload["crop_left"] = message.cropLeft;
	payload["crop_top"] = message.cropTop;
	payload["crop_right"] = message.cropRight;
	payload["crop_bottom"] = message.cropBottom;
	payload["frame_width"] = message.frameWidth;
	payload["frame_height"] = message.frameHeight;

	return payload.dump();
}

}  // namespace omniedge
