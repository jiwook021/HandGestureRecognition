#pragma once

// Thin RAII wrapper over an ONNX Runtime session. Builds the CUDA->CPU execution-provider list
// (matching infer_server.py: providers = [CUDAExecutionProvider, CPUExecutionProvider]) and logs
// the realized providers so a silent CPU fallback is visible. Shared by every ONNX runner
// (pose / gesture / dynamic / two-hand).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <tl/expected.hpp>

namespace omniedge {

class OnnxSession {
public:
	OnnxSession() = default;

	// Loads `modelPath`. When `useCuda`, requests the CUDA EP first (CPU fallback always appended).
	// Throws std::runtime_error if the model cannot be loaded (fatal — per the two-tier model).
	void initialize(const std::string& modelPath, bool useCuda);

	// Runs a single-input / single-output graph. `data` points at `shape`-many floats (row-major).
	// Returns the flattened output tensor, or an error string on a runtime failure.
	tl::expected<std::vector<float>, std::string> runSingleInput(
		const std::string& inputName, const std::string& outputName, const float* data,
		const std::vector<std::int64_t>& shape);

	[[nodiscard]] std::string inputName(std::size_t index) const;
	[[nodiscard]] std::string outputName(std::size_t index) const;
	// Declared rank of an input/output node (size of its dim vector). //
	[[nodiscard]] std::size_t inputRank(std::size_t index) const;
	// Raw declared dims of an output node (dynamic axes are negative); used by shape-contract tests.
	[[nodiscard]] std::vector<std::int64_t> outputShape(std::size_t index) const;
	[[nodiscard]] std::vector<std::string> providers() const;

private:
	Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "omniedge_onnx"};
	std::unique_ptr<Ort::Session> session_;
	Ort::AllocatorWithDefaultOptions allocator_;
	std::vector<std::string> providers_;
};

}  // namespace omniedge
