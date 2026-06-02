# C++ Coding Standards — OmniEdge_AI

All generated C++ code (the `handgesture-infer` C++ ONNX-Runtime pose worker and anything under
`src/inference_cpp/`) must comply with these rules without exception. Every C++ codegen
subagent MUST be handed this file verbatim.

## Compiler and Standard

| Setting | Value |
|:--|:--|
| **Standard** | C++20 (`set(CMAKE_CXX_STANDARD 20)`) |
| **Warnings** | `-Wall -Wextra -Wpedantic -Werror` |
| **Sanitizers** | `-fsanitize=address,undefined -fno-omit-frame-pointer` (enabled via `cmake -DOE_SANITIZE=ON`). Applied globally to all C/CXX targets; CUDA host code gets `-Xcompiler` equivalents. **Must be enabled during development and CI test builds.** |
| **Optimization (release)** | `-O3 -march=native -ffast-math` |
| **CUDA standard** | C++20 (`-std=c++20` via `CMAKE_CUDA_FLAGS`; matches host standard) |

Both host `.cpp` files and CUDA `.cu` files use C++20. nvcc 12.x fully supports C++20.

## Naming Conventions

| Category | Style | Examples |
|:--|:--|:--|
| Classes / Structs / Aliases | `PascalCase` | `ConversationModelNode`, `ShmCircularBuffer`, `OeLogger` |
| Public functions / methods | `camelCase` | `initialize()`, `processFrame()`, `stopNode()` |
| Local variables / parameters | `camelCase` | `frameSize`, `jpegBuf`, `sampleRate` |
| Private member variables | `camelCase_` (trailing `_`) | `running_`, `pubSocket_`, `cudaStream_` |
| Compile-time constants | `kPascalCase` | `kMaxTokens`, `kDefaultPort` |
| Preprocessor macros | `UPPER_CASE` | `OE_CUDA_CHECK`, `OE_LOG_JSON` |
| Namespaces | `lowercase` | `omniedge` |
| Enum members | `kPascalCase` | `State::kIdle`, `State::kListening` |
| Template type parameters | `TPascalCase` | `TValue`, `TConfig` |
| Source files | `snake_case` | |

### Variable Naming Clarity

| Bad | Good | Why |
|:--|:--|:--|
| `buf` | `engineBytes` | What's in the buffer? |
| `p00`, `p01` | `topLeftPixel`, `topRightPixel` | Bilinear corner semantics |
| `sx`, `sy` | `sourceX`, `sourceY` | Source vs destination clarity |
| `d_mask160_` | `d_segmentationMask_` | Dimensions change; purpose doesn't |
| `iou()` | `computeIntersectionOverUnion()` | Spell out the algorithm |
| `mgr_` | `moduleLauncher_` | Spell out the responsibility |

Acceptable short names: `i`, `j` (loop indices), `x`, `y` (CUDA thread coords), `it`
(iterator), `id` (identifier).

## .clang-format

- **Indentation**: hard tab (`\t`), display width 4 columns.
- Never mix tabs and spaces in the same file.

## No Magic Numbers

Bare numeric literals (except 0, 1, loop indices, array sizes) are banned. Every tunable
value must come from:

1. `Config` struct (populated from YAML via `yaml-cpp`, with defaults from
   `include/runtime_defaults.hpp`).
2. `constexpr` constants in a per-module namespace (compile-time tuning).

## Error Handling — `tl::expected`

Two-tier error model:

| Context | Mechanism | Why |
|:--|:--|:--|
| `initialize()` | `throw std::runtime_error` | Fatal — daemon restarts module |
| Runtime hot-path | `tl::expected<T, std::string>` | Expected failures handled inline |
| ZMQ receive (absence) | `std::optional<nlohmann::json>` | Poll returned nothing — retry |
| CUDA callbacks / signal handlers | `std::atomic<bool>` error flag | Cannot throw |

### Interrupt PAIR Socket Pattern

`MessageRouter` handles `stop()` wakeup via an internal PAIR socket. Modules that do NOT use
`MessageRouter` (e.g., `WebSocketBridgeNode`) must implement their own PAIR socket for
immediate `zmq::poll()` wakeup on `stop()`.

## Banned Patterns (Full Table)

| Pattern | Use Instead |
|:--|:--|
| `new` / `delete` | `std::make_unique` / `std::make_shared` |
| `malloc` / `free` | `std::vector` or `std::make_unique<T[]>` |
| `cudaMemcpy` (synchronous) | `cudaMemcpyAsync` |
| `cudaStreamSynchronize` after every kernel | Batch GPU work; sync once before host read |
| `std::mutex` held during GPU inference | Lock only shared state; never hold during `enqueueV3()` / `session.Run()` |
| `cv::resize()` + `cv::cvtColor()` on CPU before GPU inference | Fused CUDA preprocessing kernel |
| `std::vector<float>` as H2D/D2H buffer | `PinnedStagingBuffer` from `gpu/pinned_buffer.hpp` |
| OpenCV `imencode()` when data is on GPU | nvJPEG GPU encoder |
| `cudaStreamSynchronize` for cross-stream deps | `cudaStreamWaitEvent` (GPU-side sync) |
| `#ifndef` include guards | `#pragma once` |
| `sprintf` / `printf` | `spdlog` / `fmt` |
| Manual JSON string building | `nlohmann::json` |
| `system()` / `popen()` | `boost::process` |
| `std::variant<T, std::string>` for errors | `tl::expected<T, std::string>` |
| `using Json = nlohmann::json;` | Spell out full type: `nlohmann::json` |
| Function body inside `.hpp` (non-template) | Move definition to `.cpp` |
| Space indentation | Tab indentation (size 4) |
