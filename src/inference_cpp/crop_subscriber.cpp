// Implementation of CropSubscriber — ZMQ SUB ingest for hand crops (port of the SUB poll loop in
// infer_server.py). Connects to Config.cropEndpoint, subscribes to everything, and polls with an
// internal PAIR wakeup socket so stop() makes zmq::poll() return immediately (the mandated
// non-MessageRouter PAIR pattern). A small RCVHWM drops stale crops to keep the freshest frame.

#include "crop_subscriber.h"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include <zmq.hpp>
#include <zmq_addon.hpp>

#include <spdlog/spdlog.h>

#include "config.h"
#include "runtime_defaults.h"
#include "types.h"
#include "wire_protocol.h"

namespace omniedge {

namespace {

// Unique inproc endpoint for the PAIR wakeup so stop() can unblock a parked zmq::poll().
inline constexpr std::string_view kWakeEndpoint = "inproc://crop_subscriber_wake";
inline constexpr std::size_t kWakeItemIndex = 1;
inline constexpr std::size_t kSubItemIndex = 0;

}  // namespace

void CropSubscriber::initialize(const Config& config) {
	cropEndpoint_ = config.cropEndpoint;

	subSocket_ = zmq::socket_t(context_, zmq::socket_type::sub);
	subSocket_.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
	// Small RCVHWM: drop stale crops so inference stays on the freshest frame (the latency win).
	subSocket_.set(zmq::sockopt::rcvhwm, defaults::kCropReceiveHighWaterMark);
	subSocket_.set(zmq::sockopt::subscribe, "");
	subSocket_.connect(cropEndpoint_);

	// PAIR wakeup: bind the receiver, connect the sender so stop() can post a byte to it.
	wakeRecv_ = zmq::socket_t(context_, zmq::socket_type::pair);
	wakeRecv_.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
	wakeRecv_.bind(std::string(kWakeEndpoint));

	wakeSend_ = zmq::socket_t(context_, zmq::socket_type::pair);
	wakeSend_.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
	wakeSend_.connect(std::string(kWakeEndpoint));

	initialized_ = true;
	spdlog::info("subscribed to crops on {}", cropEndpoint_);
}

void CropSubscriber::runLoop(const CropHandler& onCrop, const std::atomic<bool>& stopFlag) {
	if (!initialized_) {
		throw std::runtime_error("CropSubscriber::runLoop called before initialize()");
	}

	std::array<zmq::pollitem_t, 2> items{};
	items[kSubItemIndex] = {subSocket_.handle(), 0, ZMQ_POLLIN, 0};
	items[kWakeItemIndex] = {wakeRecv_.handle(), 0, ZMQ_POLLIN, 0};

	while (!stopFlag.load()) {
		zmq::poll(items.data(), items.size(), std::chrono::milliseconds(defaults::kZmqPollTimeoutMs));

		// stop() or an external flag wins: drain the wake byte and exit promptly.
		if (stopFlag.load() || (items[kWakeItemIndex].revents & ZMQ_POLLIN) != 0) {
			zmq::message_t drain;
			while (wakeRecv_.recv(drain, zmq::recv_flags::dontwait)) {
				// drain all queued wake bytes
			}
			return;
		}

		if ((items[kSubItemIndex].revents & ZMQ_POLLIN) == 0) {
			continue;  // timeout, no crop ready
		}

		std::vector<zmq::message_t> parts;
		const zmq::recv_result_t received =
			zmq::recv_multipart(subSocket_, std::back_inserter(parts), zmq::recv_flags::dontwait);
		if (!received.has_value()) {
			continue;  // EAGAIN: nothing actually waiting
		}

		const tl::expected<CropMessage, std::string> decoded = decodeCropMessage(parts);
		if (!decoded.has_value()) {
			spdlog::warn("dropping malformed crop message: {}", decoded.error());
			continue;  // never throw out of the loop
		}

		onCrop(decoded.value());
	}
}

void CropSubscriber::stop() {
	if (!initialized_) {
		return;  // nothing to wake; idempotent no-op before initialize()
	}
	// One byte is enough to unblock the poll; dontwait keeps a repeated stop() from blocking.
	const std::array<std::uint8_t, 1> wakeByte{0};
	(void)wakeSend_.send(zmq::buffer(wakeByte), zmq::send_flags::dontwait);
}

}  // namespace omniedge
