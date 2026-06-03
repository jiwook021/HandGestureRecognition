// Benchmark.* suite: warmup + measure runInference latency on the dummy fixture (CPU EP), compute
// median / p95 ms + FPS, log via spdlog AND write a JSON report (nlohmann) before asserting the
// loose latency guardrail. A single GoogleTest timing test — no Google Benchmark dependency.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <spdlog/spdlog.h>

#include "config.h"
#include "onnx_pose_worker.h"
#include "runtime_defaults.h"
#include "types.h"

namespace {

using omniedge::Config;
using omniedge::Handedness;
using omniedge::OnnxPoseWorker;
using omniedge::PoseInput;
namespace defaults = omniedge::defaults;

double percentile(std::vector<double> sorted, double fraction) {
	if (sorted.empty()) {
		return 0.0;
	}
	std::sort(sorted.begin(), sorted.end());
	const std::size_t index = static_cast<std::size_t>(
		fraction * static_cast<double>(sorted.size() - 1) + 0.5);
	return sorted[std::min(index, sorted.size() - 1)];
}

TEST(Benchmark, PoseWorkerLatencyUnderGuardrail) {
	Config config;
	config.poseOnnxPath = std::string(OE_TEST_DATA_DIR) + "/dummy_pose_cnn.onnx";
	config.useCuda = false;  // CPU EP

	OnnxPoseWorker worker;
	ASSERT_NO_THROW(worker.initialize(config));

	PoseInput input;
	input.cropBgr = cv::Mat::zeros(defaults::kCropSize, defaults::kCropSize, CV_8UC3);
	input.handedness = Handedness::kRight;

	for (int i = 0; i < defaults::kBenchWarmupIters; ++i) {
		const auto warm = worker.runInference(input);
		ASSERT_TRUE(warm.has_value());
	}

	std::vector<double> latenciesMs;
	latenciesMs.reserve(static_cast<std::size_t>(defaults::kBenchMeasureIters));
	for (int i = 0; i < defaults::kBenchMeasureIters; ++i) {
		const auto start = std::chrono::steady_clock::now();
		const auto result = worker.runInference(input);
		const auto end = std::chrono::steady_clock::now();
		ASSERT_TRUE(result.has_value());
		latenciesMs.push_back(
			std::chrono::duration<double, std::milli>(end - start).count());
	}

	const double medianMs = percentile(latenciesMs, 0.5);
	const double p95Ms = percentile(latenciesMs, 0.95);
	const double fps = (medianMs > 0.0) ? (1000.0 / medianMs) : 0.0;
	const std::string executionProvider = std::string(defaults::kCpuProvider);

	spdlog::info("[bench] EP={} median={:.3f} ms p95={:.3f} ms fps={:.1f}",
		executionProvider, medianMs, p95Ms, fps);

	// Write the JSON report to the build dir BEFORE asserting so a slow-CPU failure still leaves it.
	nlohmann::json report;
	report["execution_provider"] = executionProvider;
	report["warmup_iters"] = defaults::kBenchWarmupIters;
	report["measure_iters"] = defaults::kBenchMeasureIters;
	report["median_ms"] = medianMs;
	report["p95_ms"] = p95Ms;
	report["fps"] = fps;
	report["max_latency_ms"] = defaults::kMaxLatencyMs;

	const std::string reportPath = std::string(OE_TEST_DATA_DIR) + "/../bench_report.json";
	std::ofstream out(reportPath);
	if (out.is_open()) {
		out << report.dump(2);
		out.close();
		spdlog::info("[bench] wrote report to {}", reportPath);
	} else {
		spdlog::warn("[bench] could not open {} for the report", reportPath);
	}

	EXPECT_LE(medianMs, defaults::kMaxLatencyMs);

	worker.stop();
}

}  // namespace
