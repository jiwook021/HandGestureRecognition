// Implementation of InferenceWorker — the top-level worker that wires every unit together and owns
// the threads (replaces PoseWorker in src/inference/infer_server.py). Threading model:
//   * ONE inference thread: CropSubscriber poll -> decode JPEG -> OnnxPoseWorker ->
//     HandStateManager -> MessageBuilder -> WebSocketServer::broadcast.
//   * Boost.Beast io_context thread(s): accept + all async writes.
//   * Optional heartbeat thread.
// stop() is ordered and idempotent (see the header comment for the exact teardown sequence).

#include "inference_worker.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <boost/asio.hpp>

#include <spdlog/spdlog.h>

#include "runtime_defaults.h"
#include "types.h"

namespace omniedge {

namespace {

// Keep io_context::run() parked even when there is momentarily no async work in flight.
using WorkGuard = boost::asio::executor_work_guard<boost::asio::io_context::executor_type>;

// File-scope work guard: created in run(), released in stop(). Optional so it can be reset on stop.
std::optional<WorkGuard> gWorkGuard;

}  // namespace

InferenceWorker::InferenceWorker(Config config)
	: config_(std::move(config)), wsServer_(io_, config_) {}

void InferenceWorker::run() {
	// --- Load every model + per-hand state. initialize() throws on a bad model/config (fatal). --- //
	// In the hybrid mediapipe path the localizer forwards pose landmarks on the wire, so the CNN
	// pose model is neither needed nor loaded (no --onnx required).
	if (config_.expectWireLandmarks) {
		spdlog::info("pose source: forwarded MediaPipe wire landmarks (CNN pose model not loaded)");
	} else {
		poseWorker_.initialize(config_);
	}
	gestureClassifier_.initialize(config_);
	dynamicRecognizer_.initialize(config_);
	twoHandModel_.initialize(config_);
	handState_.initialize(config_);
	if (config_.enableControl) {
		heartbeatClient_.initialize(config_);
	}
	cropSubscriber_.initialize(config_);

	// --- Start networking: bind/listen + accept, then run the io_context on worker threads. --- //
	wsServer_.start();
	gWorkGuard.emplace(boost::asio::make_work_guard(io_));
	const int ioThreadCount = config_.ioThreads > 0 ? config_.ioThreads : defaults::kDefaultIoThreads;
	ioThreads_.reserve(static_cast<std::size_t>(ioThreadCount));
	for (int i = 0; i < ioThreadCount; ++i) {
		ioThreads_.emplace_back([this] { io_.run(); });
	}

	// --- Optional heartbeat thread: a STOP reply drives this worker's ordered shutdown. --- //
	if (config_.enableControl) {
		heartbeatThread_ = std::thread([this] {
			heartbeatClient_.runLoop([this] { stop(); }, stopFlag_);
		});
	}

	spdlog::info("inference worker running");

	// --- Run the inference loop on its own thread, then block until shutdown. --- //
	inferenceThread_ = std::thread([this] { inferenceLoop(); });
	if (inferenceThread_.joinable()) {
		inferenceThread_.join();
	}
}

void InferenceWorker::inferenceLoop() {
	cropSubscriber_.runLoop([this](const CropMessage& message) { handleCrop(message); }, stopFlag_);
}

void InferenceWorker::handleCrop(const CropMessage& message) {
	// ERROR POLICY: a single bad crop is logged and skipped; the loop never crashes. Wrap the whole
	// per-crop pipeline so no exception escapes the inference thread.
	try {
		// Decode the JPEG ONCE; the decoded BGR crop is reused by pose + static-gesture paths.
		tl::expected<cv::Mat, std::string> decoded = preprocessor_.decodeJpeg(message.jpegBytes);
		if (!decoded.has_value()) {
			spdlog::warn("skipping crop: JPEG decode failed: {}", decoded.error());
			return;
		}
		const cv::Mat cropBgr = decoded.value();

		// Pose source: forwarded MediaPipe wire landmarks when present (real-hand, crop-relative,
		// no mirror), else the CNN pose model. Everything downstream is identical either way.
		std::vector<float> flatKeypoints;
		if (message.poseLandmarks.has_value()) {
			const std::size_t expected = static_cast<std::size_t>(defaults::kNumKeypoints)
				* static_cast<std::size_t>(config_.coordDim);
			if (message.poseLandmarks->size() != expected) {
				spdlog::warn("skipping crop: wire landmarks length {} != expected {}",
					message.poseLandmarks->size(), expected);
				return;
			}
			flatKeypoints = message.poseLandmarks.value();
		} else {
			const PoseInput input{cropBgr, message.handedness};
			tl::expected<std::vector<float>, std::string> poseKeypoints =
				poseWorker_.runInference(input);
			if (!poseKeypoints.has_value()) {
				spdlog::warn("skipping crop: pose inference failed: {}", poseKeypoints.error());
				return;
			}
			flatKeypoints = std::move(poseKeypoints.value());
		}

		tl::expected<HandPipelineOutput, std::string> pipeline = handState_.processHand(
			message, std::move(flatKeypoints), gestureClassifier_, dynamicRecognizer_,
			twoHandModel_, cropBgr);
		if (!pipeline.has_value()) {
			spdlog::warn("skipping crop: per-hand pipeline failed: {}", pipeline.error());
			return;
		}

		std::optional<std::string> payload = messageBuilder_.build(message, pipeline.value());
		if (payload.has_value()) {
			wsServer_.broadcast(std::make_shared<const std::string>(std::move(payload.value())));
		}
	} catch (const std::exception& exc) {
		spdlog::warn("skipping crop: unexpected exception in pipeline: {}", exc.what());
	} catch (...) {
		spdlog::warn("skipping crop: unknown exception in pipeline");
	}
}

void InferenceWorker::stop() {
	// Idempotent: only the first caller performs the ordered teardown.
	bool expected = false;
	if (!stopped_.compare_exchange_strong(expected, true)) {
		return;
	}

	spdlog::info("inference worker stopping");

	// 1. Signal every loop to exit, then wake the ZMQ poll loops (PAIR wakeups).
	stopFlag_.store(true);
	cropSubscriber_.stop();
	if (config_.enableControl) {
		heartbeatClient_.stop();
	}

	// 2. Join the inference + heartbeat threads (their loops have been woken).
	if (inferenceThread_.joinable()) {
		inferenceThread_.join();
	}
	if (heartbeatThread_.joinable()) {
		heartbeatThread_.join();
	}

	// 3. Tear down networking: close the acceptor + sessions, release the work guard, stop io_.
	wsServer_.stop();
	gWorkGuard.reset();
	io_.stop();
	for (std::thread& thread : ioThreads_) {
		if (thread.joinable()) {
			thread.join();
		}
	}
	ioThreads_.clear();

	// 4. Release the ONNX sessions + per-hand model windows last.
	poseWorker_.stop();
	gestureClassifier_.stop();
	dynamicRecognizer_.stop();
	twoHandModel_.stop();
}

}  // namespace omniedge
