// Entry point for the C++ hand-pose inference worker. Parses argv (mirroring parse_args in
// src/inference/infer_server.py), builds a Config, installs a non-throwing SIGINT/SIGTERM handler
// that drives an ordered shutdown, and runs the InferenceWorker. The C++ worker is CNN-only: the
// MediaPipe runs in the Python localizer; --pose-provider mediapipe makes the worker consume the
// localizer-forwarded landmarks from the crop wire (no CNN), rather than being rejected.

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/spdlog.h>

#include "config.h"
#include "inference_worker.h"
#include "runtime_defaults.h"

namespace {

// Live pose-provider names (mirror PROVIDER_CNN / mediapipe in infer_server.py).
constexpr std::string_view kProviderCnn = "cnn";
constexpr std::string_view kProviderMediapipe = "mediapipe";

// Signal handlers must not throw and run with restricted context, so they only flip an atomic and
// poke the worker through this file-scope pointer (set once before the handlers are installed).
std::atomic<omniedge::InferenceWorker*> gWorker{nullptr};

extern "C" void handleSignal(int signum) {
	(void)signum;
	omniedge::InferenceWorker* worker = gWorker.load();
	if (worker != nullptr) {
		worker->stop();  // ordered + idempotent; safe to call from the handler
	}
}

void printUsage(const char* program) {
	spdlog::error(
		"usage: {} --onnx PATH [--temporal] [--seq-len N] [--coord-dim N] [--gesture-onnx PATH] "
		"[--dynamic-onnx PATH] [--dynamic-seq-len N] [--two-hand-onnx PATH] [--two-hand-seq-len N] "
		"[--no-interaction] [--pose-provider cnn|mediapipe] [--no-smoothing] [--ws-host HOST] "
		"[--ws-port N] [--no-control] [--crop-endpoint EP] [--control-endpoint EP]",
		program);
}

// Result of parsing argv: a populated Config, or an exit code when parsing should terminate main().
struct ParseResult {
	std::optional<omniedge::Config> config;
	int exitCode = 0;
};

// Fetch the value following a flag at argv[index]; advances index. Returns false if missing.
[[nodiscard]] bool takeValue(
	int argc, char** argv, int& index, std::string_view flag, std::string& out) {
	if (index + 1 >= argc) {
		spdlog::error("missing value for {}", flag);
		return false;
	}
	++index;
	out = argv[index];
	return true;
}

[[nodiscard]] bool takeInt(
	int argc, char** argv, int& index, std::string_view flag, int& out) {
	std::string raw;
	if (!takeValue(argc, argv, index, flag, raw)) {
		return false;
	}
	try {
		out = std::stoi(raw);
	} catch (const std::exception&) {
		spdlog::error("invalid integer for {}: {}", flag, raw);
		return false;
	}
	return true;
}

ParseResult parseArgs(int argc, char** argv) {
	omniedge::Config config;
	bool haveOnnx = false;

	for (int i = 1; i < argc; ++i) {
		const std::string_view arg = argv[i];

		if (arg == "--onnx") {
			std::string value;
			if (!takeValue(argc, argv, i, arg, value)) {
				return {std::nullopt, EXIT_FAILURE};
			}
			config.poseOnnxPath = value;
			haveOnnx = true;
		} else if (arg == "--temporal") {
			config.temporalOverride = true;
		} else if (arg == "--seq-len") {
			if (!takeInt(argc, argv, i, arg, config.seqLen)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--coord-dim") {
			if (!takeInt(argc, argv, i, arg, config.coordDim)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--gesture-onnx") {
			std::string value;
			if (!takeValue(argc, argv, i, arg, value)) {
				return {std::nullopt, EXIT_FAILURE};
			}
			config.gestureOnnxPath = value;
		} else if (arg == "--dynamic-onnx") {
			std::string value;
			if (!takeValue(argc, argv, i, arg, value)) {
				return {std::nullopt, EXIT_FAILURE};
			}
			config.dynamicOnnxPath = value;
		} else if (arg == "--dynamic-seq-len") {
			if (!takeInt(argc, argv, i, arg, config.dynamicSeqLen)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--two-hand-onnx") {
			std::string value;
			if (!takeValue(argc, argv, i, arg, value)) {
				return {std::nullopt, EXIT_FAILURE};
			}
			config.twoHandOnnxPath = value;
		} else if (arg == "--two-hand-seq-len") {
			if (!takeInt(argc, argv, i, arg, config.twoHandSeqLen)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--no-interaction") {
			config.enableInteraction = false;
		} else if (arg == "--pose-provider") {
			std::string value;
			if (!takeValue(argc, argv, i, arg, value)) {
				return {std::nullopt, EXIT_FAILURE};
			}
			if (value == kProviderMediapipe) {
				// Hybrid path: MediaPipe still runs in the Python localizer; it forwards its
				// landmarks on the crop wire and the worker uses them as the pose (no CNN).
				config.expectWireLandmarks = true;
			} else if (value == kProviderCnn) {
				config.expectWireLandmarks = false;  // inline ONNX pose path
			} else {
				spdlog::error("unknown --pose-provider '{}' (expected cnn or mediapipe)", value);
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--no-smoothing") {
			config.enableSmoothing = false;
		} else if (arg == "--ws-host") {
			if (!takeValue(argc, argv, i, arg, config.wsHost)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--ws-port") {
			if (!takeInt(argc, argv, i, arg, config.wsPort)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--no-control") {
			config.enableControl = false;
		} else if (arg == "--crop-endpoint") {
			if (!takeValue(argc, argv, i, arg, config.cropEndpoint)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "--control-endpoint") {
			if (!takeValue(argc, argv, i, arg, config.controlEndpoint)) {
				return {std::nullopt, EXIT_FAILURE};
			}
		} else if (arg == "-h" || arg == "--help") {
			printUsage(argv[0]);
			return {std::nullopt, EXIT_SUCCESS};
		} else {
			spdlog::error("unknown argument: {}", arg);
			printUsage(argv[0]);
			return {std::nullopt, EXIT_FAILURE};
		}
	}

	// --onnx is required only for the CNN pose path; the mediapipe (wire-landmarks) path runs no CNN.
	if (!haveOnnx && !config.expectWireLandmarks) {
		spdlog::error("--onnx is required (unless --pose-provider mediapipe forwards wire landmarks)");
		printUsage(argv[0]);
		return {std::nullopt, EXIT_FAILURE};
	}
	// Forwarded MediaPipe landmarks are crop-relative 21x2; only coord_dim 2 is supported there.
	if (config.expectWireLandmarks && config.coordDim != omniedge::defaults::kMinCoordDim) {
		spdlog::error("--pose-provider mediapipe requires --coord-dim 2 (wire landmarks are 2D)");
		return {std::nullopt, EXIT_FAILURE};
	}

	return {std::move(config), EXIT_SUCCESS};
}

}  // namespace

int main(int argc, char** argv) {
	ParseResult parsed = parseArgs(argc, argv);
	if (!parsed.config.has_value()) {
		return parsed.exitCode;
	}
	const omniedge::Config& config = parsed.config.value();

	spdlog::info("pose model: {}", config.poseOnnxPath);
	if (config.gestureOnnxPath.has_value()) {
		spdlog::info("static-gesture model: {}", config.gestureOnnxPath.value());
	}
	if (config.dynamicOnnxPath.has_value()) {
		spdlog::info("dynamic-gesture model: {}", config.dynamicOnnxPath.value());
	}
	if (config.twoHandOnnxPath.has_value()) {
		spdlog::info("two-hand interaction model: {}", config.twoHandOnnxPath.value());
	}
	spdlog::info("websocket bind: ws://{}:{}", config.wsHost, config.wsPort);
	spdlog::info("crop endpoint: {} (SUB)", config.cropEndpoint);
	spdlog::info(
		"control endpoint: {} (heartbeat {})", config.controlEndpoint,
		config.enableControl ? "enabled" : "disabled");
	spdlog::info("pose provider: {}",
		config.expectWireLandmarks ? kProviderMediapipe : kProviderCnn);

	try {
		omniedge::InferenceWorker worker(config);
		gWorker.store(&worker);

		std::signal(SIGINT, handleSignal);
		std::signal(SIGTERM, handleSignal);

		worker.run();  // blocks until stopped

		gWorker.store(nullptr);
	} catch (const std::exception& exc) {
		gWorker.store(nullptr);
		spdlog::error("fatal: {}", exc.what());
		return EXIT_FAILURE;
	}

	spdlog::info("inference worker shut down cleanly");
	return EXIT_SUCCESS;
}
