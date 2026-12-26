cmake_minimum_required(VERSION 3.20)
project(housho LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# housho runs Muse Glimmer 1.5 on its own CUDA engine (src/native). No llama.cpp or GGML code is linked.
find_path(NVML_INCLUDE nvml.h HINTS /usr/local/cuda/include ENV CUDA_HOME PATH_SUFFIXES include REQUIRED)
find_library(NVML_LIB nvidia-ml REQUIRED)
find_package(OpenMP REQUIRED)

# GGUF reader, tokenizer and chat template
add_library(housho_native STATIC
  src/native/gguf.cpp
  src/native/vision_image.cpp
  src/native/tokenizer.cpp
)
target_include_directories(housho_native PUBLIC include)
target_compile_options(housho_native PRIVATE -Wall -Wextra -O2)
target_link_libraries(housho_native PUBLIC OpenMP::OpenMP_CXX)

add_executable(native_tokenize tests/native_tokenize.cpp)
target_link_libraries(native_tokenize housho_native)
add_executable(native_chat_template_test tests/native_chat_template_test.cpp)
target_link_libraries(native_chat_template_test housho_native)

# no model and no GPU needed
add_executable(test_experience tests/test_experience.cpp src/memory/experience.cpp)
target_include_directories(test_experience PRIVATE include third_party)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  # Muse Glimmer 1.5 on the GPU (sm_80, sm_86, sm_89)
  add_library(housho_muse_cuda STATIC src/native/cuda/muse.cu src/native/cuda/vision.cu src/native/cuda/kv.cu)
  set_target_properties(housho_muse_cuda PROPERTIES CUDA_ARCHITECTURES "80;86;89;120" CUDA_STANDARD 17)
  target_link_libraries(housho_muse_cuda PUBLIC housho_native CUDA::cudart)
  add_executable(native_vision_check tests/native_vision_check.cpp)
  target_link_libraries(native_vision_check housho_muse_cuda)
  add_executable(native_muse_check tests/native_muse_check.cpp)
  target_link_libraries(native_muse_check housho_muse_cuda)
  add_executable(native_muse_bench tests/native_muse_bench.cpp)
  target_link_libraries(native_muse_bench housho_muse_cuda)
  add_executable(native_muse_profile tests/native_muse_profile.cpp)
  target_link_libraries(native_muse_profile housho_muse_cuda)

  # The agent runtime: scheduler, memory, agents and the Engine on MuseGpu
  add_library(housho_rt_native STATIC
    src/inference/engine_native.cpp
    src/scheduler/scheduler.cpp
    src/telemetry/telemetry.cpp
    src/memory/memory.cpp
    src/memory/experience.cpp
    src/agent/agent.cpp
  )
  target_include_directories(housho_rt_native PUBLIC include PRIVATE third_party ${NVML_INCLUDE})
  target_link_libraries(housho_rt_native PUBLIC housho_muse_cuda ${NVML_LIB} pthread)
  add_executable(housho-agent-native examples/agent_cli.cpp)
  target_link_libraries(housho-agent-native housho_rt_native)
  add_executable(housho-serve src/server/serve.cpp third_party/cpp-httplib/httplib.cpp)
  target_include_directories(housho-serve PRIVATE third_party third_party/cpp-httplib)
  target_link_libraries(housho-serve housho_rt_native)
  add_executable(test_agent_native tests/test_agent.cpp)
  target_link_libraries(test_agent_native housho_rt_native)
endif()
