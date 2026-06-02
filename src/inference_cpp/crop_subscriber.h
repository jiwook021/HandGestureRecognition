#pragma once

// ZMQ SUB ingest for hand crops (port of the SUB loop in infer_server.py). Connects to
// Config.cropEndpoint (tcp 5557), subscribes to everything, and polls with an internal PAIR
// wakeup socket so stop() makes zmq::poll() return immediately (the mandated non-MessageRouter
// PAIR pattern). Decodes each message via wire_protocol and hands the decoded CropMessage to the
// callback; malformed messages are logged and skipped. Sets a small RCVHWM to drop stale crops
// (the Python SUB sets none) — keeps the inference thread on the freshest frame.

#include <atomic>
#include <functional>
#include <string>

#include <zmq.hpp>

#include "config.h"
#include "types.h"

namespace omniedge {

class CropSubscriber {
public:
	using CropHandler = std::function<void(const CropMessage&)>;

	CropSubscriber() = default;

	void initialize(const Config& config);  // throws std::runtime_error on socket setup failure

	// Blocking poll loop: dispatches decoded crops to `onCrop` until `stopFlag` is set or stop()
	// wakes the poll. Returns when the loop exits.
	void runLoop(const CropHandler& onCrop, const std::atomic<bool>& stopFlag);

	// Sends one byte on the wakeup PAIR so a blocked zmq::poll() returns at once. Idempotent.
	void stop();

private:
	zmq::context_t context_{1};
	zmq::socket_t subSocket_;
	zmq::socket_t wakeRecv_;  // PAIR bound to an inproc endpoint, polled alongside subSocket_
	zmq::socket_t wakeSend_;  // PAIR connected to wakeRecv_; stop() sends on it
	std::string cropEndpoint_;
	bool initialized_ = false;
};

}  // namespace omniedge
