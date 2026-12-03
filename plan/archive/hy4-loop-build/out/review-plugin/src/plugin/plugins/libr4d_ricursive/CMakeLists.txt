# libr4d_ricursive -- minimal RDNA4 (gfx12xx) kernel library for Ricursive models.
#
# Built in radiance-exl3-oot, or standalone against an installed Radiance ABI 46 SDK:
#   cmake -S plugins/libr4d_ricursive -B build -DCMAKE_PREFIX_PATH=<radiance prefix>
set(R4D_BUILD_HIP OFF)
set(R4D_GPU_TARGETS "")

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_ricursive LANGUAGES CXX)
  find_package(radiance 46 REQUIRED)
  rad_plugin_defaults()

  option(EXL3_BUILD_TESTS "Build host and device unit tests" ON)
  option(EXL3_BUILD_HIP "Build HIP device kernels when ROCm gfx12 is available" ON)
  if(EXL3_BUILD_TESTS)
    enable_testing()
  endif()

  if(EXL3_BUILD_HIP AND RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
    rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
    if(NOT R4D_GPU_TARGETS AND DEFINED CMAKE_HIP_ARCHITECTURES AND CMAKE_HIP_ARCHITECTURES)
      foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(_arch MATCHES "^gfx12")
          list(APPEND R4D_GPU_TARGETS "${_arch}")
        endif()
      endforeach()
    endif()
    if(R4D_GPU_TARGETS)
      set(CMAKE_HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
      enable_language(HIP)
      rad_hip_rule_fixes()
      set(R4D_BUILD_HIP ON)
    else()
      message(STATUS
        "libr4d_ricursive: RDNA4 (gfx12xx) target not found in RAD_GPU_TARGETS or CMAKE_HIP_ARCHITECTURES; building host tests only")
    endif()
  endif()
else()
  set(R4D_BUILD_HIP ${EXL3_OOT_HIP})
  set(R4D_GPU_TARGETS "${EXL3_OOT_GFX12_TARGETS}")
endif()

find_library(R4D_RICURSIVE_LIBM m)

if(EXL3_BUILD_TESTS)
  add_executable(libr4d_ricursive_host_test
    tests/libr4d_ricursive_host_test.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
  )
  target_include_directories(libr4d_ricursive_host_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(TARGET exl3_test_headers)
    target_link_libraries(libr4d_ricursive_host_test PRIVATE exl3_test_headers)
  else()
    target_include_directories(libr4d_ricursive_host_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
    target_link_libraries(libr4d_ricursive_host_test PRIVATE radiance::abi)
  endif()
  if(R4D_RICURSIVE_LIBM)
    target_link_libraries(libr4d_ricursive_host_test PRIVATE ${R4D_RICURSIVE_LIBM})
  endif()
  add_test(NAME libr4d_ricursive_host_test COMMAND libr4d_ricursive_host_test)
  set_tests_properties(libr4d_ricursive_host_test PROPERTIES LABELS "host;unit;fast")
endif()

if(R4D_BUILD_HIP)
  set(R4D_UNITS
    r4d_attn_paged_gqa10
    r4d_dflash_conv_t4_g16_bf16
    r4d_valres
  )
  set(R4D_SRC "")
  foreach(unit ${R4D_UNITS})
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
    if(NOT EXISTS "${src}")
      message(FATAL_ERROR "libr4d_ricursive unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    list(APPEND R4D_SRC "${src}")
  endforeach()

  rad_add_plugin(libr4d_ricursive kernels
    SOURCES     r4d_rows.cpp r4d_shapes.cpp
    HIP_SOURCES ${R4D_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  set_target_properties(libr4d_ricursive PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  if(R4D_RICURSIVE_LIBM)
    target_link_libraries(libr4d_ricursive PRIVATE ${R4D_RICURSIVE_LIBM})
  endif()

  if(EXL3_BUILD_TESTS)
    add_executable(libr4d_ricursive_claim_test tests/libr4d_ricursive_claim_test.cpp)
    target_include_directories(libr4d_ricursive_claim_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(TARGET exl3_test_headers)
      target_link_libraries(libr4d_ricursive_claim_test PRIVATE exl3_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_ricursive_claim_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_ricursive_claim_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    add_test(NAME libr4d_ricursive_claim_test
      COMMAND libr4d_ricursive_claim_test $<TARGET_FILE:libr4d_ricursive>)
    set_tests_properties(libr4d_ricursive_claim_test PROPERTIES LABELS "host;unit;fast")
  endif()
endif()
