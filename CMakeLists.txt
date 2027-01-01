cmake_minimum_required(VERSION 3.20)
project(SilenceArc LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(WIN32)
    add_definitions(-DUNICODE -D_UNICODE -DNOMINMAX)
endif()

include(FetchContent)
FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.1)
FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/heads/main.zip)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(json imgui googletest)

add_library(imgui_lib STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx11.cpp
)
target_include_directories(imgui_lib SYSTEM PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui_lib PUBLIC d3d11 dxgi)
if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Clang")
    target_compile_options(imgui_lib PRIVATE -w)
endif()

file(GLOB LZ_CANDIDATES "C:/Program Files/LevelZeroSDK/*")
list(SORT LZ_CANDIDATES COMPARE NATURAL ORDER DESCENDING)
list(GET LZ_CANDIDATES 0 LZ_DEFAULT)
set(SILENCE_ARC_LEVEL_ZERO_ROOT "${LZ_DEFAULT}" CACHE PATH "Level Zero SDK root")
find_path(LEVEL_ZERO_INCLUDE_DIR NAMES level_zero/ze_api.h HINTS "${SILENCE_ARC_LEVEL_ZERO_ROOT}/include")
find_library(LEVEL_ZERO_LIB NAMES ze_loader HINTS "${SILENCE_ARC_LEVEL_ZERO_ROOT}/lib")
if(NOT LEVEL_ZERO_INCLUDE_DIR OR NOT LEVEL_ZERO_LIB)
    message(FATAL_ERROR "Level Zero SDK not found.")
endif()
get_filename_component(LEVEL_ZERO_LIB_DIR "${LEVEL_ZERO_LIB}" DIRECTORY)
link_directories(${LEVEL_ZERO_LIB_DIR})

if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    link_directories("C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib")
    find_package(DNNL REQUIRED)
    find_package(MKL REQUIRED)
    find_library(MKL_SYCL_DFT NAMES mkl_sycl_dft_dll mkl_sycl_dft HINTS "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
    if(NOT TARGET IntelSYCL::SYCL)
        add_library(IntelSYCL::SYCL INTERFACE IMPORTED)
    endif()
endif()

function(sa_flags T VIS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
        target_compile_options(${T} ${VIS} -fsycl /EHsc /utf-8 --target=x86_64-pc-windows-msvc -Wall -Wextra -Wno-ignored-attributes)
        target_link_options(${T} ${VIS} -fsycl --target=x86_64-pc-windows-msvc)
    endif()
endfunction()

add_library(df_shared SHARED IMPORTED)
set_target_properties(df_shared PROPERTIES
    IMPORTED_IMPLIB "${CMAKE_CURRENT_SOURCE_DIR}/df.dll.lib"
    IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/df.dll"
)

add_library(silence_arc_infra STATIC
    src/df3_net.cpp
    src/sycl_engine.cpp
    src/audio_engine.cpp
    src/gpu_telemetry.cpp
    src/app_ui.cpp
    src/infrastructure/deep_filter_adapter.cpp
)
target_include_directories(silence_arc_infra PUBLIC include)
target_include_directories(silence_arc_infra SYSTEM PUBLIC third_party/miniaudio ${LEVEL_ZERO_INCLUDE_DIR} tests)
target_link_libraries(silence_arc_infra PUBLIC imgui_lib df_shared nlohmann_json::nlohmann_json ze_loader dwmapi)
if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    sa_flags(silence_arc_infra PUBLIC)
    target_link_libraries(silence_arc_infra PUBLIC DNNL::dnnl MKL::MKL)
    if(MKL_SYCL_DFT)
        target_link_libraries(silence_arc_infra PUBLIC "${MKL_SYCL_DFT}")
    endif()
endif()
add_custom_command(TARGET silence_arc_infra POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/df.dll" "${CMAKE_BINARY_DIR}/df.dll"
)

add_executable(silence_arc src/main.cpp)
target_link_libraries(silence_arc PRIVATE silence_arc_infra)

enable_testing()
function(sa_gtest NAME SRC)
    add_executable(${NAME} ${SRC})
    target_link_libraries(${NAME} PRIVATE GTest::gtest_main silence_arc_infra)
    add_test(NAME ${NAME} COMMAND ${NAME})
endfunction()
function(sa_test NAME SRC)
    add_executable(${NAME} ${SRC})
    target_link_libraries(${NAME} PRIVATE silence_arc_infra)
    add_test(NAME ${NAME} COMMAND ${NAME})
endfunction()

sa_gtest(AudioEngineTest      tests/test_audio_engine.cpp)
sa_gtest(AudioMetricsTest     tests/test_audio_metrics.cpp)
sa_gtest(AttenuationLimitTest tests/test_attenuation_limit.cpp)
sa_gtest(NoiseSuppressionTest tests/test_noise_suppression.cpp)
sa_gtest(E2ELoopbackTest              tests/test_e2e_loopback.cpp)
sa_gtest(E2ESamplesTest               tests/test_e2e_samples.cpp)
sa_gtest(E2EProductionAudioTest       tests/test_e2e_production.cpp)
sa_gtest(E2EProductionReliabilityTest tests/test_e2e_reliability.cpp)
sa_gtest(TelemetryTest        tests/test_telemetry_provider.cpp)
sa_gtest(BackendParityTest    tests/test_backend_parity.cpp)
sa_gtest(GpuDirectTest        tests/test_gpu_direct.cpp)
sa_gtest(GpuStressTest        tests/test_gpu_stress.cpp)

sa_test(UIManagerTest         tests/test_ui_manager.cpp)
sa_test(SYCLDiscoveryTest     tests/test_sycl_discovery.cpp)
sa_test(GPUBridgeTest         tests/test_gpu_bridge.cpp)
sa_test(KernelCorrectnessTest tests/test_kernel_correctness.cpp)
sa_test(NNLayersTest          tests/test_nn_layers.cpp)
sa_test(PipelineLatencyBench  tests/bench_pipeline_latency.cpp)
