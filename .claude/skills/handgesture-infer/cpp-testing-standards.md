# C++ Testing Standards — GoogleTest (OmniEdge_AI)

All generated C++ tests for the `handgesture-infer` ONNX-Runtime pose worker (everything under
`src/inference_cpp/tests/`) comply with these rules. **Hand this file verbatim to every C++ test
subagent**, alongside `cpp-coding-standards.md`. It is the C++ analog of
`python-testing-standards.md` and targets the **pinned `OnnxPoseWorker` API** declared in the
`SKILL.md` authoritative contract — it does not invent symbol names.

## Framework and Build

| Setting | Value |
|:--|:--|
| **Framework** | GoogleTest + GoogleMock |
| **Acquire** | CMake `find_package(GTest CONFIG)`; fall back to `FetchContent` (pinned tag) if absent |
| **Discovery** | `include(GoogleTest); gtest_discover_tests(<target>)` so `ctest` runs them |
| **Test files** | `src/inference_cpp/tests/*_test.cpp`; one target `inference_cpp_tests` |
| **Standard** | C++20 — same as production (`cpp-coding-standards.md`) |
| **Flags** | **Test builds MUST enable ASan/UBSan** (`-DOE_SANITIZE=ON`, `-fsanitize=address,undefined`) and `-Wall -Wextra -Wpedantic -Werror` — exactly the dev/CI build per `cpp-coding-standards.md` |
| **Run** | `ctest --output-on-failure` |

Tests obey `cpp-coding-standards.md` (naming, no magic numbers, `tl::expected`, `#pragma once`,
`spdlog`/`nlohmann::json`, tab indent). GoogleTest macros (`TEST`, `TEST_F`, `EXPECT_*`,
`ASSERT_*`) are the only sanctioned assertion mechanism.

## Shared dummy-ONNX fixture (train ↔ infer contract bridge)

A test fixture provides a tiny dummy `.onnx` (NOT a trained model) implementing the export
contract — a `[*, 21, D]` output with **named dynamic axes** (`batch`). It is the **same contract**
`handgesture-train`'s `tests/test_export_onnx.py` validates, so the C++ session test and the Python
round-trip test agree on node names, dynamic axes, and output shape. Generate it in a CMake test
fixture (e.g. a small Python helper invoked at configure/test time) or check a checked-in dummy
into `tests/data/`; do not depend on a real training run.

## End-to-End Tests — target the pinned `OnnxPoseWorker` API

The worker API is pinned in `SKILL.md` (namespace `omniedge`, `src/inference_cpp/`):
`initialize(const Config&)` (throws `std::runtime_error` on fatal), `runInference(crop) ->
tl::expected<std::vector<float>, std::string>` (returns `21*D` keypoints), `stop()` (PAIR-socket
wakeup). Tests use **exactly** these names.

### `onnx_pose_worker_test.cpp` — model execution core
- **`initialize` happy path:** a `Config` pointing at the dummy `.onnx` → `initialize()` succeeds;
  the loaded session's input/output node shapes match the contract (`[*, 21, D]`, dynamic batch).
- **`initialize` failure:** a bad model path → `initialize()` **throws `std::runtime_error`**
  (`EXPECT_THROW`), per the two-tier error model.
- **`runInference` happy path:** feed a synthetic crop buffer (fixed input size) →
  result is a `tl::expected` **value** holding `21 * D` finite floats (`EXPECT_TRUE(result)`, size
  check, no NaN/Inf).
- **`runInference` malformed input:** a wrong-size/garbage crop → result is the **error branch**
  (`tl::expected` unexpected), and the process does **not** crash or abort (ASan/UBSan clean).

### `zmq_flow_test.cpp` — IPC end-to-end + graceful stop
- The test binds a PUB and publishes a synthetic crop JSON on `tcp://127.0.0.1:5557`; the worker
  SUBs, decodes, runs inference, and emits keypoints — assert keypoints of size `21*D` are produced.
- **Graceful shutdown:** after start, `stop()` **returns promptly** (assert it completes within a
  short timeout) — verifies the mandated **PAIR-socket wakeup** so `zmq::poll()` exits immediately
  and does not hang.

## Inference Benchmark (canonical) — `bench_infer_test.cpp`

A **single GoogleTest timing test** — no second dependency (no Google Benchmark) to avoid drift.

- Builds an `OnnxPoseWorker` on the dummy `.onnx`, then times `runInference` / the underlying
  `session.Run()` on a fixed-size crop: `warmup` iterations discarded, then `measure` iterations.
- Reports **median** and **p95** latency (ms) and **throughput (FPS)** to console (`spdlog`) and a
  JSON file; note the active **execution provider (CPU vs CUDA)** in the report.
- **Threshold (report + configurable budget):** `EXPECT_LE(medianMs, kMaxLatencyMs)`, where
  `kMaxLatencyMs` is a **loose default** in `Config` (or a per-module `constexpr`) generous enough
  not to flake on slow/CPU CI. It measures and reports first; the assertion is a guardrail.
- Labeled/separable from correctness tests (own test suite or a `Benchmark.*` name) so CI can run
  it on demand.

## Banned in tests

| Pattern | Use instead |
|:--|:--|
| Inventing a worker class/method name | the pinned `OnnxPoseWorker` API from `SKILL.md` |
| Depending on a real trained `.onnx` | the generated dummy-ONNX fixture (`[*,21,D]`, dynamic axes) |
| `assert()` / raw `if (...) abort()` | GoogleTest `EXPECT_*` / `ASSERT_*` |
| Sanitizers off in the test build | `-DOE_SANITIZE=ON` (ASan/UBSan) — mandatory |
| A tight latency SLA that flakes | report median/p95 + `EXPECT_LE(medianMs, kMaxLatencyMs)` (loose) |
| `std::cout` for benchmark output | `spdlog` + a JSON report file |
| A second benchmark dependency | one GoogleTest timing test |
