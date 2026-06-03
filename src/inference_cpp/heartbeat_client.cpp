// Implementation of HeartbeatClient — Lazy-Pirate REQ heartbeat client to the orchestrator
// (port of PoseWorker._heartbeat_loop / _open_req_socket in src/inference/infer_server.py).
// Sends a HEARTBEAT control envelope every kHeartbeatPeriodS to Config.controlEndpoint, honoring a
// STOP reply. REQ is strict send->recv lockstep, so on a recv timeout the socket is closed and
// recreated rather than wedged. Owns a PAIR wakeup so stop() returns promptly.

#include "heartbeat_client.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include <zmq.hpp>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "runtime_defaults.h"

namespace omniedge {

namespace {

// Unique inproc endpoint for the PAIR wakeup so stop() can unblock a parked zmq::poll().
inline constexpr std::string_view kWakeEndpoint = "inproc://heartbeat_wake";

// Control wire JSON keys (match contracts.py CONTROL_KEY_*).
inline constexpr std::string_view kControlKeyCommand = "command";
inline constexpr std::string_view kControlKeyStage = "stage";
inline constexpr std::string_view kControlKeyPayload = "payload";

// Control verbs (match contracts.py ControlCommand).
inline constexpr std::string_view kCommandHeartbeat = "HEARTBEAT";
inline constexpr std::string_view kCommandStop = "STOP";

// Build the HEARTBEAT envelope EXACTLY as encode_control_message produces it:
//   {"command": "HEARTBEAT", "stage": "infer", "payload": {}}
[[nodiscard]] std::string buildHeartbeatEnvelope() {
	nlohmann::json envelope;
	envelope[std::string(kControlKeyCommand)] = std::string(kCommandHeartbeat);
	envelope[std::string(kControlKeyStage)] = std::string(defaults::kStageName);
	envelope[std::string(kControlKeyPayload)] = nlohmann::json::object();
	return envelope.dump();
}

}  // namespace

void HeartbeatClient::initialize(const Config& config) {
	controlEndpoint_ = config.controlEndpoint;

	reqSocket_ = zmq::socket_t(context_, zmq::socket_type::req);
	reqSocket_.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
	reqSocket_.set(zmq::sockopt::rcvtimeo, defaults::kHeartbeatRecvTimeoutMs);
	reqSocket_.connect(controlEndpoint_);

	// PAIR wakeup: bind the receiver, connect the sender so stop() can post a byte to it.
	wakeRecv_ = zmq::socket_t(context_, zmq::socket_type::pair);
	wakeRecv_.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
	wakeRecv_.bind(std::string(kWakeEndpoint));

	wakeSend_ = zmq::socket_t(context_, zmq::socket_type::pair);
	wakeSend_.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
	wakeSend_.connect(std::string(kWakeEndpoint));

	initialized_ = true;
	spdlog::info("heartbeat client connected to {}", controlEndpoint_);
}

void HeartbeatClient::runLoop(
	const std::function<void()>& onStopRequested, const std::atomic<bool>& stopFlag) {
	if (!initialized_) {
		throw std::runtime_error("HeartbeatClient::runLoop called before initialize()");
	}

	const std::string heartbeat = buildHeartbeatEnvelope();
	const auto period = std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::duration<double>(defaults::kHeartbeatPeriodS));

	while (!stopFlag.load()) {
		// Wait one heartbeat period, but wake immediately when stop() posts on the PAIR socket.
		zmq::pollitem_t wakeItem{wakeRecv_.handle(), 0, ZMQ_POLLIN, 0};
		zmq::poll(&wakeItem, 1, period);
		if (stopFlag.load() || (wakeItem.revents & ZMQ_POLLIN) != 0) {
			zmq::message_t drain;
			while (wakeRecv_.recv(drain, zmq::recv_flags::dontwait)) {
				// drain all queued wake bytes
			}
			return;
		}

		// REQ strict send->recv lockstep. A failed/absent reply means recreate the socket.
		bool exchangeOk = true;
		try {
			(void)reqSocket_.send(zmq::buffer(heartbeat), zmq::send_flags::none);
		} catch (const zmq::error_t& exc) {
			spdlog::warn("heartbeat send failed; recreating REQ socket: {}", exc.what());
			exchangeOk = false;
		}

		zmq::message_t reply;
		if (exchangeOk) {
			zmq::recv_result_t received;
			try {
				received = reqSocket_.recv(reply, zmq::recv_flags::none);
			} catch (const zmq::error_t& exc) {
				spdlog::warn("heartbeat recv failed; recreating REQ socket: {}", exc.what());
				exchangeOk = false;
			}
			if (exchangeOk && !received.has_value()) {
				// RCVTIMEO elapsed with no reply: a REQ stuck mid-exchange must be recreated.
				spdlog::warn("heartbeat reply timed out; recreating REQ socket");
				exchangeOk = false;
			}
		}

		if (!exchangeOk) {
			// Lazy-Pirate: discard the wedged REQ socket and connect a fresh one, then continue.
			reqSocket_.close();
			reqSocket_ = zmq::socket_t(context_, zmq::socket_type::req);
			reqSocket_.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
			reqSocket_.set(zmq::sockopt::rcvtimeo, defaults::kHeartbeatRecvTimeoutMs);
			reqSocket_.connect(controlEndpoint_);
			continue;
		}

		// Parse the reply: a STOP verb triggers onStopRequested() and ends the loop.
		const std::string replyText(static_cast<const char*>(reply.data()), reply.size());
		nlohmann::json envelope = nlohmann::json::parse(replyText, nullptr, /*allow_exceptions=*/false);
		if (envelope.is_discarded() || !envelope.contains(std::string(kControlKeyCommand))) {
			spdlog::debug("ignoring malformed control reply");
			continue;
		}
		const std::string command =
			envelope[std::string(kControlKeyCommand)].get<std::string>();
		if (command == kCommandStop) {
			spdlog::info("orchestrator requested STOP");
			onStopRequested();
			return;
		}
	}
}

void HeartbeatClient::stop() {
	if (!initialized_) {
		return;  // nothing to wake; idempotent no-op before initialize()
	}
	// One byte is enough to unblock the poll; dontwait keeps a repeated stop() from blocking.
	const std::array<std::uint8_t, 1> wakeByte{0};
	(void)wakeSend_.send(zmq::buffer(wakeByte), zmq::send_flags::dontwait);
}

}  // namespace omniedge
