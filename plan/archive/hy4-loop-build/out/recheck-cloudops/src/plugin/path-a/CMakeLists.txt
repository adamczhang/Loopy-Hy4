# Two-plugin build against a read-only Radiance 2.4.1 build tree. Reuse the
# unmodified r3.1 release's libr4d_hy4flash and exl3i binaries in the run home.
cmake_minimum_required(VERSION 3.24)

set(RADIANCE_SRC "/run/media/adam-zhang/LAB/Projects/Radiance" CACHE PATH "Radiance source")
set(RADIANCE_BUILD "${RADIANCE_SRC}/build" CACHE PATH "Radiance build tree")
set(ROCM_ROOT "/opt/rocm/core-10.2" CACHE PATH "ROCm prefix")
set(CMAKE_HIP_COMPILER "${ROCM_ROOT}/lib/llvm/bin/clang++" CACHE FILEPATH "HIP compiler")
set(CMAKE_HIP_ARCHITECTURES gfx1201 CACHE STRING "GPU target")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
project(radiance_looped_hy4 LANGUAGES CXX HIP)

file(STRINGS "${RADIANCE_SRC}/abi/rad_abi.h" abi_line REGEX "^#define[ \t]+RAD_ABI_VERSION[ \t]")
string(REGEX MATCH "[0-9]+" abi_version "${abi_line}")
if(NOT abi_version EQUAL 46 OR NOT EXISTS "${RADIANCE_BUILD}/rad_include/arch")
  message(FATAL_ERROR "Path A needs the Radiance ABI 46 build tree with generated rad_include")
endif()

# Same ABI target layout as radiance-looped-qfn, with no edits to the stock tree.
add_library(rad_abi INTERFACE)
add_library(radiance::abi ALIAS rad_abi)
target_include_directories(rad_abi INTERFACE "${RADIANCE_SRC}/abi" "${RADIANCE_BUILD}/rad_include")
target_include_directories(rad_abi SYSTEM INTERFACE "${ROCM_ROOT}/include")
target_compile_definitions(rad_abi INTERFACE
  RAD_DEFAULT_HOME="/usr/local/share/radiance" RAD_HAVE_HIP=1 __HIP_PLATFORM_AMD__=1)
set(RAD_PLUGIN_OUT "${CMAKE_BINARY_DIR}/radiance_home")
set(RAD_HIP_FOUND ON)
set(RAD_GPU_TARGETS "${CMAKE_HIP_ARCHITECTURES}")
set(RAD_HIP_RUNTIME "${ROCM_ROOT}/lib/libamdhip64.so")
set(RAD_PLUGIN_INSTALL OFF)
include("${RADIANCE_SRC}/cmake/RadAddPlugin.cmake")
rad_hip_rule_fixes()

set(src "${CMAKE_CURRENT_SOURCE_DIR}/..")
rad_add_plugin(hyv4flash architectures
  SOURCES "${src}/plugins/hyv4flash_exl3/hyv4flash.cpp"
  INCLUDES "${src}/common/exl3_arch" "${src}/common/exl3import/include"
           "${src}/common/exl3import/common")
rad_add_plugin(hy4loop kernels
  SOURCES "${src}/kernels/hy4loop/loop_lerp.cpp"
  HIP_SOURCES "${src}/kernels/hy4loop/loop_lerp.hip"
  GPU_TARGETS ${RAD_GPU_TARGETS})
target_compile_options(hy4loop PRIVATE -ffp-contract=off)

option(HY4_LOOP_GRAPH_TESTS "Build host-only graph checks" OFF)
set(HY4_STOCK_SOURCE "" CACHE PATH "Pristine r3.1 checkout for graph comparison")
if(HY4_LOOP_GRAPH_TESTS)
  if(NOT EXISTS "${HY4_STOCK_SOURCE}/plugins/hyv4flash_exl3/hyv4flash.cpp")
    message(FATAL_ERROR "Set HY4_STOCK_SOURCE to the pristine r3.1 checkout")
  endif()
  foreach(variant IN ITEMS fork stock)
    set(target hy4_loop_graph_${variant})
    set(tree "${src}")
    if(variant STREQUAL "stock")
      set(tree "${HY4_STOCK_SOURCE}")
    endif()
    add_executable(${target} "${src}/tests/loop_graph_test.cpp"
                   "${RADIANCE_SRC}/core/util/rad_util.cpp")
    target_compile_definitions(${target} PRIVATE
      HY4_GRAPH_SOURCE="${tree}/plugins/hyv4flash_exl3/hyv4flash.cpp")
    if(variant STREQUAL "stock")
      target_compile_definitions(${target} PRIVATE HY4_GRAPH_STOCK=1)
    endif()
    target_include_directories(${target} PRIVATE "${RADIANCE_SRC}/tests" "${RADIANCE_SRC}/core"
      "${tree}/common/exl3_arch" "${tree}/common/exl3import/include"
      "${tree}/common/exl3import/common")
    target_link_libraries(${target} PRIVATE radiance::abi ${CMAKE_DL_LIBS} pthread)
  endforeach()
endif()

if(HY4_LOOP_GRAPH_TESTS)
  add_executable(hy4_loop_lerp_test "${src}/tests/loop_lerp_test.cpp")
  target_link_libraries(hy4_loop_lerp_test PRIVATE radiance::abi "${RAD_HIP_RUNTIME}"
    ${CMAKE_DL_LIBS})
  add_dependencies(hy4_loop_lerp_test hy4loop)
endif()
