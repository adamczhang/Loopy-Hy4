# radiance-exl3-oot -- standalone out-of-tree EXL3-V3 plugins for Radiance (plugin ABI 46).
#
# Builds against an installed Radiance v2.4.x SDK prefix without access to the engine source tree:
#
#   cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=/path/to/radiance-install
#   cmake --build build -j
#   ctest --test-dir build -L host --output-on-failure
#
# Individual plugins can be toggled with -DEXL3_BUILD_<NAME>=ON|OFF.

cmake_minimum_required(VERSION 3.24)
project(radiance_exl3_oot LANGUAGES C CXX)

set(EXL3_OOT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND CMAKE_MODULE_PATH "${EXL3_OOT_ROOT}/cmake")

find_package(radiance 46 REQUIRED)
include(Exl3OotHelpers)
exl3_require_abi46()
rad_plugin_defaults()

option(EXL3_BUILD_TESTS   "Build host and device unit tests" ON)
option(EXL3_BUILD_HIP     "Build HIP device kernels when ROCm gfx12 is available" ON)
option(EXL3_BUILD_KERNELS "Build exl3i gfx12 kernel plugin" ON)
option(EXL3_BUILD_QUANT   "Build exl3quant quantiser importer plugin" ON)
option(EXL3_BUILD_QWEN35  "Build qwen35_exl3 and qwen35moe_exl3 plugins" ON)
option(EXL3_BUILD_GEMMA4  "Build gemma4_exl3 plugin" ON)
option(EXL3_BUILD_BAILING "Build bailing_exl3 plugin" ON)
option(EXL3_BUILD_NEMOTRONH "Build nemotronh_exl3 plugin" ON)
option(EXL3_BUILD_HY4     "Build hyv4flash architecture plugin and libr4d_hy4flash gfx12 kernel plugin" ON)
option(EXL3_BUILD_RICURSIVE "Build ricursive_exl3 architecture plugin and libr4d_ricursive gfx12 kernel plugin" ON)

if(EXL3_BUILD_TESTS)
  enable_testing()
endif()

# Enable HIP at root scope when the installed Radiance SDK has HIP and gfx12 targets.
set(EXL3_OOT_HIP OFF)
if((EXL3_BUILD_KERNELS OR EXL3_BUILD_HY4 OR EXL3_BUILD_RICURSIVE) AND EXL3_BUILD_HIP)
  if(RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
    if(NOT DEFINED EXL3_OOT_GFX12_TARGETS OR NOT EXL3_OOT_GFX12_TARGETS)
      rad_plugin_gpu_targets(EXL3_OOT_GFX12_TARGETS "^gfx12")
    endif()
    if(NOT EXL3_OOT_GFX12_TARGETS AND DEFINED CMAKE_HIP_ARCHITECTURES AND CMAKE_HIP_ARCHITECTURES)
      foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(_arch MATCHES "^gfx12")
          list(APPEND EXL3_OOT_GFX12_TARGETS "${_arch}")
        endif()
      endforeach()
    endif()
    if(EXL3_OOT_GFX12_TARGETS)
      set(CMAKE_HIP_ARCHITECTURES "${EXL3_OOT_GFX12_TARGETS}")
      enable_language(HIP)
      rad_hip_rule_fixes()
      set(EXL3_OOT_HIP ON)
    else()
      message(WARNING "EXL3_BUILD_HIP=ON, but no gfx12 GPU target was found in RAD_GPU_TARGETS or CMAKE_HIP_ARCHITECTURES; building host-only exl3i tests (exl3i.so skipped).")
    endif()
  else()
    message(WARNING "EXL3_BUILD_HIP=ON, but the installed Radiance SDK has HIP disabled; building host-only exl3i tests (exl3i.so skipped).")
  endif()
endif()

# ---------------------------------------------------------------- shared OOT layers (no .so)
# 1. Shared EXL3-V3 wire format, schemas and C99 reference decoder.
add_library(exl3_import_headers INTERFACE)
target_include_directories(exl3_import_headers INTERFACE
  ${EXL3_OOT_ROOT}/common/exl3import/include
  ${EXL3_OOT_ROOT}/common/exl3import/common
)
target_link_libraries(exl3_import_headers INTERFACE radiance::abi)

# Bit-exact C99 decoder objects: -ffp-contract=off is required everywhere (plugins and tests)
# so FMA contraction never shifts the Hadamard decode off the reference oracle.
add_library(exl3_import_c OBJECT
  ${EXL3_OOT_ROOT}/common/exl3import/common/exl3_decode.c
  ${EXL3_OOT_ROOT}/common/exl3import/common/exl3i_decode.c
)
set_target_properties(exl3_import_c PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
)
target_compile_options(exl3_import_c PRIVATE -ffp-contract=off -Wall -Wextra)
target_link_libraries(exl3_import_c PUBLIC exl3_import_headers)

# 2. Shared EXL3 architecture helpers (single source for qwen35_exl3, gemma4_exl3, bailing_exl3).
add_library(exl3_arch_common INTERFACE)
target_include_directories(exl3_arch_common INTERFACE
  ${EXL3_OOT_ROOT}/common/exl3_arch
)
target_link_libraries(exl3_arch_common INTERFACE exl3_import_headers)

# 3. Standalone OOT host test headers (rad_test.h, arch_fakes.h).
add_library(exl3_test_headers INTERFACE)
target_include_directories(exl3_test_headers INTERFACE
  ${EXL3_OOT_ROOT}/common/tests
)
target_link_libraries(exl3_test_headers INTERFACE radiance::abi)

if(EXL3_BUILD_TESTS)
  add_executable(exl3_arch_m1_test common/tests/exl3_arch_m1_test.cpp)
  target_link_libraries(exl3_arch_m1_test PRIVATE exl3_arch_common exl3_test_headers)
  add_test(NAME exl3_arch_m1_test COMMAND exl3_arch_m1_test)
  set_tests_properties(exl3_arch_m1_test PROPERTIES LABELS "host;unit;fast")

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(
    NAME exl3_recipe_check_test
    COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s ${EXL3_OOT_ROOT}/tools/tests -p "test_*.py" -v
  )
  set_tests_properties(exl3_recipe_check_test PROPERTIES LABELS "host;unit;fast")
endif()

# ---------------------------------------------------------------- plugins
if(EXL3_BUILD_KERNELS)
  add_subdirectory(plugins/exl3i)
endif()
if(EXL3_BUILD_QUANT)
  add_subdirectory(plugins/exl3quant)
endif()
if(EXL3_BUILD_QWEN35)
  add_subdirectory(plugins/qwen35_exl3)
endif()
if(EXL3_BUILD_GEMMA4)
  add_subdirectory(plugins/gemma4_exl3)
endif()
if(EXL3_BUILD_BAILING)
  add_subdirectory(plugins/bailing_exl3)
endif()
if(EXL3_BUILD_NEMOTRONH)
  add_subdirectory(plugins/nemotronh_exl3)
endif()
if(EXL3_BUILD_HY4)
  add_subdirectory(plugins/hyv4flash_exl3)
  if(EXL3_OOT_HIP)
    add_subdirectory(plugins/libr4d_hy4flash)
  endif()
endif()
if(EXL3_BUILD_RICURSIVE)
  add_subdirectory(plugins/ricursive_exl3)
  add_subdirectory(plugins/libr4d_ricursive)
endif()
