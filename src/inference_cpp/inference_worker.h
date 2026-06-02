#pragma once

// Top-level worker: wires every unit together and owns the threads. Replaces PoseWorker in
// infer_server.py. Threading model (see the repo plan):
//   * ONE inference thread: CropSubscriber poll -> decode JPEG -> OnnxPoseWorker -> HandStateManager
//     -> MessageBuilder -> WebSocketServer::broadcast. ALL ONNX runs + all per-hand state live here.
//   * Boost.Beast io_context thread(s): accept + all async writes.
//   * Optional heartbeat thread.
// stop() ordering: set flag -> CropSubscriber::stop()/HeartbeatClient::stop() (PAIR wakeups) ->
// join inference/heartbeat threads -> WebSocketServer::stop() + io_context.stop() -> join io
// thread(s) -> release ONNX sessions. Idempotent.

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include <boost/asio.hpp>

#include "config.h"
#include "crop_subscriber.h"
#include "dynamic_gesture_recognizer.h"
#include "gesture_classifier.h"
#include "hand_state_manager.h"
#include "heartbeat_client.h"
#include "image_preprocessor.h"
#include "message_builder.h"
#include "onnx_pose_worker.h"
#include "two_hand_model.h"
#include "types.h"
#include "websocket_server.h"

namespace omniedge {

class InferenceWorker {
public:
	explicit InferenceWorker(Config config);

	void run();   // load models (throws on failure), start threads, block until stopped
	void stop();  // ordered, idempotent shutdown

private:
	void inferenceLoop();
	void handleCrop(const CropMessage& message);

	Config config_;
	std::atomic<bool> stopFlag_{false};
	std::atomic<bool> stopped_{false};

	// Inference-thread-owned components. //
	OnnxPoseWorker poseWorker_;
	GestureClassifier gestureClassifier_;
	DynamicGestureRecognizer dynamicRecognizer_;
	TwoHandModel twoHandModel_;
	HandStateManager handState_;
	ImagePreprocessor preprocessor_;
	MessageBuilder messageBuilder_;
	CropSubscriber cropSubscriber_;
	HeartbeatClient heartbeatClient_;

	// Networking: io_ MUST precede wsServer_ (wsServer_ holds a reference to it). //
	boost::asio::io_context io_;
	WebSocketServer wsServer_;

	std::thread inferenceThread_;
	std::thread heartbeatThread_;
	std::vector<std::thread> ioThreads_;
};

}  // namespace omniedge
