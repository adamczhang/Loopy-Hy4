cmake_minimum_required(VERSION 3.24)
project(rad_decode_dump LANGUAGES CXX)

# Engine (2026-12-03): unmodified stock Radiance v2.4.1 (its build's internal archives, read-only)
# plus keptn's plugin r3.2 with our loop (keptn branch hy4-loop/port-r3.2, commit 8452620), whose
# exl3quant.so carries the EXL3-V3 decoder (keptn/common/exl3import/common/exl3i_decode.c). Nothing
# here is built inside either tree: configure with -B outside them.
set(RAD_SOURCE "/run/media/adam-zhang/LAB/Projects/Radiance" CACHE PATH "Stock Radiance v2.4.1 checkout")
set(RAD_BUILD "${RAD_SOURCE}/build" CACHE PATH "Stock Radiance v2.4.1 build")
set(KEPTN_BUILD "/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/build-hy4loop"
    CACHE PATH "keptn r3.2 + hy4-loop build (commit 8452620)")
set(ROCM_ROOT "/opt/rocm/core-10.2" CACHE PATH "ROCm the stock build links (RAD_HIP_RUNTIME)")
set(RAD_LIBQUANT "${RAD_BUILD}/radiance_home/quantizers/libquant.so" CACHE FILEPATH "Stock libquant")
set(RAD_EXL3QUANT "${KEPTN_BUILD}/radiance_home/quantizers/exl3quant.so" CACHE FILEPATH "keptn exl3quant")

set(ARCHIVES core/rad_core core/rad_json core/rad_simd vendor/rad_vendor_llama
    vendor/rad_vendor_yyjson vendor/rad_vendor_httplib vendor/rad_vendor_ryml)
foreach(archive IN LISTS ARCHIVES)
    get_filename_component(dir "${archive}" DIRECTORY)
    get_filename_component(name "${archive}" NAME)
    set(path "${RAD_BUILD}/${dir}/lib${name}.a")
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "Missing stock Radiance library: ${path}")
    endif()
    add_library("${name}" STATIC IMPORTED)
    set_target_properties("${name}" PROPERTIES IMPORTED_LOCATION "${path}")
endforeach()

foreach(plugin IN ITEMS "${RAD_LIBQUANT}" "${RAD_EXL3QUANT}")
    if(NOT EXISTS "${plugin}")
        message(FATAL_ERROR "Missing decoder plugin: ${plugin}")
    endif()
endforeach()

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libswscale libswresample libavutil)
find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_library(HIP_RUNTIME amdhip64 PATHS "${ROCM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(HSA_RUNTIME hsa-runtime64 PATHS "${ROCM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(rad-decode-dump main.cpp)
# The same language level and defines as the stock build's rad-convert, so the internal headers
# (RadFile, Registry, EncodedView) lay out as librad_core.a was compiled.
target_compile_features(rad-decode-dump PRIVATE cxx_std_20)
target_include_directories(rad-decode-dump PRIVATE
    "${RAD_SOURCE}/core" "${RAD_SOURCE}/abi" "${RAD_BUILD}/rad_include")
target_include_directories(rad-decode-dump SYSTEM PRIVATE "${ROCM_ROOT}/include")
target_compile_definitions(rad-decode-dump PRIVATE
    RAD_HAVE_HIP=1 __HIP_PLATFORM_AMD__=1
    RAD_LIBQUANT="${RAD_LIBQUANT}" RAD_EXL3QUANT="${RAD_EXL3QUANT}")
# Match rad-convert's exported plugin ABI and link line (whole rad_core, OpenMP, core-10.2 HIP).
set_target_properties(rad-decode-dump PROPERTIES ENABLE_EXPORTS ON
    BUILD_RPATH "${ROCM_ROOT}/lib")
target_link_libraries(rad-decode-dump PRIVATE
    "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>"
    rad_vendor_llama rad_json rad_simd rad_vendor_yyjson rad_vendor_httplib rad_vendor_ryml
    PkgConfig::FFMPEG "${HIP_RUNTIME}" "${HSA_RUNTIME}" OpenMP::OpenMP_CXX Threads::Threads
    ${CMAKE_DL_LIBS})
