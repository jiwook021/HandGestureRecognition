// IPC end-to-end + prompt-stop test for CropSubscriber: a PUB publishes a byte-correct 5-part crop
// on a dedicated loopback port; the subscriber's runLoop decodes it and the captured handler
// records the crop; then stop() wakes the poll and the loop thread joins promptly.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <zmq.hpp>
#include <zmq_addon.hpp>

#include "config.h"
#include "crop_subscriber.h"
#include "runtime_defaults.h"
#include "test_support.h"
#include "types.h"

namespace {

using omniedge::Config;
using omniedge::CropMessage;
using omniedge::CropSubscriber;
using omniedge::Handedness;
namespace defaults = omniedge::defaults;

constexpr char kEndpoint[] = "tcp://127.0.0.1:5599";  // dedicated port, avoids the live pipeline
constexpr double kPublishTs = 42.0;
constexpr std::int32_t kCropExtent = 128;
constexpr std::int32_t kFrameW = 640;
constexpr std::int32_t kFrameH = 480;

std::vector<zmq::message_t> buildCropParts(const std::vector<std::uint8_t>& jpeg) {
	std::vector<zmq::message_t> parts;
	parts.push_back(omniedge::test::makeDoublePart(kPublishTs));
	parts.push_back(omniedge::test::makeDoublePart(defaults::kDefaultConfidence));
	parts.push_back(omniedge::test::makeGeometryPart(0, 0, kCropExtent, kCropExtent, kFrameW, kFrameH));
	parts.push_back(omniedge::test::makeStringPart(std::string(defaults::kHandednessLeft)));
	parts.push_back(omniedge::test::makeBytesPart(jpeg));
	return parts;
}

TEST(ZmqFlow, ReceivesPublishedCropThenStopsPromptly) {
	zmq::context_t pubContext(1);
	zmq::socket_t publisher(pubContext, zmq::socket_type::pub);
	publisher.set(zmq::sockopt::linger, defaults::kSocketLingerMs);
	publisher.bind(kEndpoint);

	Config config;
	config.cropEndpoint = kEndpoint;
	CropSubscriber subscriber;
	ASSERT_NO_THROW(subscriber.initialize(config));

	std::mutex mutex;
	std::condition_variable cv;
	std::optional<CropMessage> received;
	const auto handler = [&](const CropMessage& crop) {
		std::lock_guard<std::mutex> lock(mutex);
		received = crop;
		cv.notify_all();
	};

	std::atomic<bool> stopFlag{false};
	std::thread loopThread([&]() { subscriber.runLoop(handler, stopFlag); });

	// PUB/SUB slow-joiner: keep republishing until the handler fires (or we time out).
	const std::vector<std::uint8_t> jpeg = omniedge::test::makeCropJpeg();
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
	bool got = false;
	while (std::chrono::steady_clock::now() < deadline) {
		std::vector<zmq::message_t> parts = buildCropParts(jpeg);
		zmq::send_multipart(publisher, parts);
		std::unique_lock<std::mutex> lock(mutex);
		if (cv.wait_for(lock, std::chrono::milliseconds(10),
				[&]() { return received.has_value(); })) {
			got = true;
			break;
		}
	}

	EXPECT_TRUE(got);
	if (got) {
		std::lock_guard<std::mutex> lock(mutex);
		ASSERT_TRUE(received.has_value());
		EXPECT_EQ(received->handedness, Handedness::kLeft);
		EXPECT_DOUBLE_EQ(received->ts, kPublishTs);
		EXPECT_EQ(received->frameWidth, kFrameW);
	}

	// PAIR-socket wakeup: stop() must make the blocked poll return so the thread joins promptly.
	// std::thread has no timed join, so run the join on a helper and wait on its future with a
	// timeout: if stop() failed to wake the poll the future would NOT be ready in time.
	subscriber.stop();
	std::promise<void> joinedPromise;
	std::future<void> joinedFuture = joinedPromise.get_future();
	std::thread joiner([&]() {
		loopThread.join();
		joinedPromise.set_value();
	});
	const std::future_status status = joinedFuture.wait_for(std::chrono::seconds(3));
	EXPECT_EQ(status, std::future_status::ready);
	if (status != std::future_status::ready) {
		// stop() did not wake the poll (would be a production bug). Force the wake again so the
		// helper can complete and the suite does not hang at teardown.
		stopFlag = true;
		subscriber.stop();
		joinedFuture.wait();
	}
	joiner.join();
}

}  // namespace
