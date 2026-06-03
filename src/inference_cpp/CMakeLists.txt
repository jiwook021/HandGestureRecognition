# C++ inference worker for HandGestureRecognition.
#
# Replaces the compute path of src/inference/infer_server.py: SUB hand crops from ZMQ 5557, run
# pose + gesture + dynamic + two-hand ONNX, One-Euro smoothing + rule-based interaction detectors,
# host the browser WebSocket (Boost.Beast) on 8765. Capture + MediaPipe localizer stay in Python.
#
# Two configure profiles (see the repo plan / README):
#   Release worker : -DCMAKE_BUILD_TYPE=Release -DOE_SANITIZE=OFF -DBUILD_TESTING=OFF
#   Sanitized test : -DCMAKE_BUILD_TYPE=Debug   -DOE_SANITIZE=ON  -DBUILD_TESTING=ON
#
# We do NOT enable the CUDA language: there are no .cu sources. The ONNX Runtime CUDA EP is loaded
# at runtime from libonnxruntime_providers_cuda.so (RPATH below), so nvcc is not needed to build.

cmake_minimum_required(VERSION 3.24)
project(inference_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(OE_SANITIZE "Enable ASan/UBSan (mandatory for the test build)" OFF)

# Repo root holds third_party/tl/expected.hpp (vendored). //
get_filename_component(OE_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(OE_ONNXRUNTIME_LIB_DIR "/usr/local/onnxruntime/lib")

# --------------------------------------------------------------------------------------------- #
# Shared compile/link flags as an INTERFACE target (lib + exe + tests all inherit one definition) #
# --------------------------------------------------------------------------------------------- #
add_library(oe_cxx_flags INTERFACE)
target_compile_options(oe_cxx_flags INTERFACE
	-Wall -Wextra -Wpedantic -Werror
	# -ffast-math implies -ffinite-math-only, under which the compiler assumes no NaN/Inf and
	# constant-folds std::isfinite/isnan to true. That silently defeats the MessageBuilder NaN
	# guard (the "NaN poisons JSON -> no hands" failure). Re-enable finite-math semantics AFTER
	# -ffast-math (GCC honors the last flag) so we keep the speed but keep working NaN checks.
	$<$<CONFIG:Release>:-O3;-march=native;-ffast-math;-fno-finite-math-only>)
if(OE_SANITIZE)
	target_compile_options(oe_cxx_flags INTERFACE
		-fsanitize=address,undefined -fno-omit-frame-pointer)
	target_link_options(oe_cxx_flags INTERFACE -fsanitize=address,undefined)
endif()

# --------------------------------------------------------------------------------------------- #
# Vendored header-only tl::expected -> #include <tl/expected.hpp>                                 #
# --------------------------------------------------------------------------------------------- #
add_library(tl_expected INTERFACE)
target_include_directories(tl_expected INTERFACE "${OE_REPO_ROOT}/third_party")

# --------------------------------------------------------------------------------------------- #
# External dependencies (all installed; see plan)                                                #
# --------------------------------------------------------------------------------------------- #
find_package(onnxruntime CONFIG REQUIRED PATHS "${OE_ONNXRUNTIME_LIB_DIR}/cmake/onnxruntime")
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(spdlog REQUIRED)
find_package(nlohmann_json 3 REQUIRED)
find_package(Boost 1.83 REQUIRED COMPONENTS system thread)
find_package(Threads REQUIRED)

# cppzmq (header) + libzmq. Prefer the CONFIG package; fall back to bare header + lib lookup. //
find_package(cppzmq QUIET)
if(NOT cppzmq_FOUND)
	find_path(OE_ZMQ_HPP zmq.hpp REQUIRED)
	find_library(OE_LIBZMQ NAMES zmq REQUIRED)
endif()

add_library(oe_zmq INTERFACE)
if(cppzmq_FOUND)
	target_link_libraries(oe_zmq INTERFACE cppzmq)
else()
	target_include_directories(oe_zmq INTERFACE "${OE_ZMQ_HPP}")
	target_link_libraries(oe_zmq INTERFACE "${OE_LIBZMQ}")
endif()

# --------------------------------------------------------------------------------------------- #
# Worker library: every *.cpp in this dir except main.cpp                                         #
# --------------------------------------------------------------------------------------------- #
file(GLOB OE_WORKER_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
list(REMOVE_ITEM OE_WORKER_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")

add_library(inference_cpp_worker STATIC ${OE_WORKER_SOURCES})
target_include_directories(inference_cpp_worker PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(inference_cpp_worker PUBLIC
	oe_cxx_flags
	tl_expected
	onnxruntime::onnxruntime
	${OpenCV_LIBS}
	spdlog::spdlog
	nlohmann_json::nlohmann_json
	Boost::system
	Boost::thread
	oe_zmq
	Threads::Threads)

# --------------------------------------------------------------------------------------------- #
# Worker executable (the binary the supervisor launches)                                         #
# --------------------------------------------------------------------------------------------- #
add_executable(inference_cpp_worker_main "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
target_link_libraries(inference_cpp_worker_main PRIVATE inference_cpp_worker oe_cxx_flags)
# Find libonnxruntime + its provider .so (CUDA/TensorRT) at load time. //
set_target_properties(inference_cpp_worker_main PROPERTIES
	BUILD_RPATH "${OE_ONNXRUNTIME_LIB_DIR}"
	INSTALL_RPATH "${OE_ONNXRUNTIME_LIB_DIR}")

# --------------------------------------------------------------------------------------------- #
# Tests (GoogleTest via find_package, FetchContent fallback). Sanitizers MUST be on.             #
# --------------------------------------------------------------------------------------------- #
include(CTest)
if(BUILD_TESTING)
	if(NOT OE_SANITIZE)
		message(FATAL_ERROR
			"The test build MUST enable sanitizers: configure with -DOE_SANITIZE=ON "
			"(cpp-testing-standards.md). Refusing to build tests without ASan/UBSan.")
	endif()

	# Need BOTH GTest::gtest_main and GTest::gmock. A system GTest package that lacks gmock is
	# treated as "not found" so the FetchContent fallback (which provides both) kicks in. //
	find_package(GTest CONFIG QUIET)
	if(NOT GTest_FOUND OR NOT TARGET GTest::gmock)
		message(STATUS "GTest (with gmock) not found — fetching googletest v1.15.2")
		include(FetchContent)
		FetchContent_Declare(googletest
			GIT_REPOSITORY https://github.com/google/googletest.git
			GIT_TAG v1.15.2)
		set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
		FetchContent_MakeAvailable(googletest)
	endif()

	file(GLOB OE_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/*_test.cpp")
	if(OE_TEST_SOURCES)
		add_executable(inference_cpp_tests ${OE_TEST_SOURCES})
		target_link_libraries(inference_cpp_tests PRIVATE
			inference_cpp_worker oe_cxx_flags GTest::gtest_main GTest::gmock)
		target_compile_definitions(inference_cpp_tests PRIVATE
			OE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
		set_target_properties(inference_cpp_tests PROPERTIES
			BUILD_RPATH "${OE_ONNXRUNTIME_LIB_DIR}")
		include(GoogleTest)
		gtest_discover_tests(inference_cpp_tests)
	endif()
endif()
