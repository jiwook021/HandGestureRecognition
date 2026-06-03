// Implementation of OnnxSession — thin RAII wrapper over an ONNX Runtime session.
// Mirrors load_model() in src/inference/infer_server.py (CUDA EP first, CPU fallback).

#include "onnx_session.h"

#include <stdexcept>
#include <utility>

#include <spdlog/spdlog.h>

#include "runtime_defaults.h"

namespace omniedge {

void OnnxSession::initialize(const std::string& modelPath, bool useCuda) {
	providers_.clear();
	spdlog::info(
		"loading ONNX model from {} (requested providers: {})", modelPath,
		useCuda ? "CUDA then CPU" : "CPU only");

	// Try CUDA first when requested, then fall back to CPU. ORT does NOT auto-fall-back from an
	// explicitly appended CUDA EP: a missing device or driver throws inside the Ort::Session
	// CONSTRUCTOR (e.g. "CUDA failure 100: no CUDA-capable device is detected"), not at append
	// time. So we attempt to BUILD the CUDA session and, on failure, rebuild CPU-only — which
	// reproduces the effective behavior of Python ORT's [CUDA, CPU] provider list.
	if (useCuda) {
		try {
			Ort::SessionOptions cudaOptions;
			OrtCUDAProviderOptions cudaProviderOptions{};
			cudaOptions.AppendExecutionProvider_CUDA(cudaProviderOptions);
			session_ = std::make_unique<Ort::Session>(env_, modelPath.c_str(), cudaOptions);
			providers_.emplace_back(defaults::kCudaProvider);
			providers_.emplace_back(defaults::kCpuProvider);
			spdlog::info("ONNX model loaded on the CUDA execution provider: {}", modelPath);
			return;
		} catch (const Ort::Exception& exception) {
			spdlog::warn(
				"CUDA execution provider unavailable ({}); falling back to CPU-only",
				exception.what());
		}
	}

	// CPU-only path (requested, or the CUDA attempt above failed). //
	try {
		Ort::SessionOptions cpuOptions;
		session_ = std::make_unique<Ort::Session>(env_, modelPath.c_str(), cpuOptions);
		providers_.clear();
		providers_.emplace_back(defaults::kCpuProvider);
		spdlog::info("ONNX model loaded on the CPU execution provider: {}", modelPath);
	} catch (const Ort::Exception& exception) {
		throw std::runtime_error(
			"failed to load ONNX model '" + modelPath + "': " + exception.what());
	}
}

tl::expected<std::vector<float>, std::string> OnnxSession::runSingleInput(
	const std::string& inputName, const std::string& outputName, const float* data,
	const std::vector<std::int64_t>& shape) {
	if (session_ == nullptr) {
		return tl::unexpected<std::string>("ONNX session not initialized");
	}

	try {
		Ort::MemoryInfo memoryInfo =
			Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

		std::size_t elementCount = 1;
		for (std::int64_t dimension : shape) {
			elementCount *= static_cast<std::size_t>(dimension);
		}

		// ORT does not mutate the input buffer; const_cast is safe for the C++ tensor view.
		Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
			memoryInfo, const_cast<float*>(data), elementCount, shape.data(), shape.size());

		const char* inputNames[] = {inputName.c_str()};
		const char* outputNames[] = {outputName.c_str()};

		std::vector<Ort::Value> outputs = session_->Run(
			Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 1);

		const float* outputData = outputs.front().GetTensorData<float>();
		Ort::TensorTypeAndShapeInfo shapeInfo = outputs.front().GetTensorTypeAndShapeInfo();
		std::size_t outputCount = shapeInfo.GetElementCount();
		return std::vector<float>(outputData, outputData + outputCount);
	} catch (const Ort::Exception& exception) {
		return tl::unexpected<std::string>(exception.what());
	}
}

std::string OnnxSession::inputName(std::size_t index) const {
	Ort::AllocatedStringPtr name =
		session_->GetInputNameAllocated(index, const_cast<Ort::AllocatorWithDefaultOptions&>(allocator_));
	return std::string(name.get());
}

std::string OnnxSession::outputName(std::size_t index) const {
	Ort::AllocatedStringPtr name =
		session_->GetOutputNameAllocated(index, const_cast<Ort::AllocatorWithDefaultOptions&>(allocator_));
	return std::string(name.get());
}

std::size_t OnnxSession::inputRank(std::size_t index) const {
	Ort::TypeInfo typeInfo = session_->GetInputTypeInfo(index);
	Ort::ConstTensorTypeAndShapeInfo shapeInfo = typeInfo.GetTensorTypeAndShapeInfo();
	return shapeInfo.GetShape().size();
}

std::vector<std::int64_t> OnnxSession::outputShape(std::size_t index) const {
	Ort::TypeInfo typeInfo = session_->GetOutputTypeInfo(index);
	Ort::ConstTensorTypeAndShapeInfo shapeInfo = typeInfo.GetTensorTypeAndShapeInfo();
	return shapeInfo.GetShape();
}

std::vector<std::string> OnnxSession::providers() const {
	return providers_;
}

}  // namespace omniedge
