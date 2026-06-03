#pragma once

// Worker configuration. FROZEN: the single Config the whole worker is built from. Populated by
// main.cpp's CLI parser (mirroring src/inference/infer_server.py's argparse flags) overlaid on the
// defaults below. All tunables live here or in runtime_defaults.h — no magic numbers elsewhere.

#include <optional>
#include <string>

#include "runtime_defaults.h"

namespace omniedge {

// Thresholds for the rule-based Apple-Vision-Pro interaction detectors (pinch_detector.py).
struct InteractionConfig {
	int singleWindowFrames = defaults::kSingleWindowFrames;
	double pinchThreshold = defaults::kPinchThreshold;
	int holdFrames = defaults::kHoldFrames;
	int doubleTapFrames = defaults::kDoubleTapFrames;
	int clickMaxFrames = defaults::kClickMaxFrames;
	double dragThreshold = defaults::kDragThreshold;
	double zScale = defaults::kZScale;             // dormant: CNN-only path supplies no depth
	int twoHandWindowFrames = defaults::kTwoHandWindowFrames;
	double zoomThreshold = defaults::kZoomThreshold;
	double rotateThreshold = defaults::kRotateThreshold;
	double panThreshold = defaults::kPanThreshold;
	int graceFrames = defaults::kGraceFrames;
};

struct Config {
	// --- Model paths --- //
	std::string poseOnnxPath;                       // required (--onnx)
	std::optional<std::string> gestureOnnxPath;     // --gesture-onnx (static gesture; optional)
	std::optional<std::string> dynamicOnnxPath;     // --dynamic-onnx (temporal gesture; optional)
	std::optional<std::string> twoHandOnnxPath;     // --two-hand-onnx (learned 2-hand; optional)

	// --- Pose model properties --- //
	std::optional<bool> temporalOverride;           // --temporal; nullopt -> auto rank-detect
	int seqLen = defaults::kDefaultSeqLen;          // --seq-len
	int dynamicSeqLen = defaults::kDefaultDynamicSeqLen;     // --dynamic-seq-len
	int twoHandSeqLen = defaults::kDefaultTwoHandSeqLen;     // --two-hand-seq-len
	int coordDim = defaults::kDefaultCoordDim;      // --coord-dim (D in [2, 3])

	// --- ONNX I/O name overrides (nullopt -> query the session, fall back to defaults::kOnnx*) --- //
	std::optional<std::string> poseInputName;
	std::optional<std::string> poseOutputName;
	std::optional<std::string> gestureInputName;
	std::optional<std::string> gestureOutputName;
	std::optional<std::string> dynamicInputName;
	std::optional<std::string> dynamicOutputName;
	std::optional<std::string> twoHandInputName;
	std::optional<std::string> twoHandOutputName;

	// --- Endpoints / ports --- //
	std::string cropEndpoint{defaults::kCropPubEndpoint};       // SUB connect (crops in)
	std::string controlEndpoint{defaults::kControlEndpoint};    // REQ connect (heartbeat)
	std::string wsHost{defaults::kWebsocketHost};               // --ws-host
	int wsPort = defaults::kWebsocketPort;                      // --ws-port
	int ioThreads = defaults::kDefaultIoThreads;

	// --- Toggles --- //
	// Hybrid mediapipe path: when true (set by --pose-provider mediapipe), the worker uses the
	// localizer-forwarded pose landmarks from the crop message and does NOT load/run the CNN.
	bool expectWireLandmarks = false;
	bool useCuda = true;                            // CUDA EP first, CPU fallback (matches Python)
	bool enableInteraction = true;                  // !(--no-interaction)
	bool enableSmoothing = true;                    // !(--no-smoothing)
	bool enableControl = true;                      // !(--no-control)

	// --- Smoothing tuning --- //
	double smoothMinCutoff = defaults::kSmoothMinCutoff;
	double smoothBeta = defaults::kSmoothBeta;

	// --- Interaction tuning --- //
	InteractionConfig interaction;
};

}  // namespace omniedge
