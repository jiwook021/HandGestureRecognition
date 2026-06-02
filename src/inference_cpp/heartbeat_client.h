#pragma once

// Lazy-Pirate REQ heartbeat client to the orchestrator (port of the heartbeat loop in
// infer_server.py). Sends a HEARTBEAT every kHeartbeatPeriodS to Config.controlEndpoint (tcp 5556)
// with stage = defaults::kStageName ("infer"), using the contracts.py control wire EXACTLY: UTF-8
// JSON {"command": "HEARTBEAT", "stage": "infer", "payload": {}} (encode_control_message). A STOP
// reply triggers onStopRequested(). Owns a PAIR wakeup socket so stop() returns promptly.

#include <atomic>
#include <functional>
#include <string>

#include <zmq.hpp>

#include "config.h"

namespace omniedge {

class HeartbeatClient {
public:
	HeartbeatClient() = default;

	void initialize(const Config& config);  // throws std::runtime_error on socket setup failure

	// Beats until `stopFlag` is set or stop() wakes it. Calls onStopRequested() if the orchestrator
	// replies STOP. Robust to a missing/slow orchestrator (recv timeout + socket recreate).
	void runLoop(const std::function<void()>& onStopRequested, const std::atomic<bool>& stopFlag);

	void stop();  // PAIR-socket wakeup; idempotent

private:
	zmq::context_t context_{1};
	zmq::socket_t reqSocket_;
	zmq::socket_t wakeRecv_;
	zmq::socket_t wakeSend_;
	std::string controlEndpoint_;
	bool initialized_ = false;
};

}  // namespace omniedge
