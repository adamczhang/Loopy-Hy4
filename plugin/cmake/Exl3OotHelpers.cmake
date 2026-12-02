# Exl3OotHelpers.cmake -- shared ABI 46 guard, C99 decoder contract and OOT test helpers.

include_guard(GLOBAL)

function(exl3_require_abi46)
  if(NOT DEFINED RADIANCE_ABI_VERSION)
    message(FATAL_ERROR "RADIANCE_ABI_VERSION is not defined; call find_package(radiance 46 REQUIRED) first")
  endif()
  if(NOT RADIANCE_ABI_VERSION EQUAL 46)
    message(FATAL_ERROR
      "radiance-exl3-oot requires Radiance plugin ABI 46; found ABI ${RADIANCE_ABI_VERSION}. "
      "Point CMAKE_PREFIX_PATH at a Radiance v2.4.x install prefix.")
  endif()
endfunction()

# Add an architecture claim test that dlopens the built plugin .so with RTLD_NOW against
# the standalone OOT host stubs (no rad_core dependency).
function(exl3_add_claim_test target source)
  cmake_parse_arguments(C "" "" "PLUGIN_TARGETS" ${ARGN})
  add_executable(${target}
    ${source}
    ${EXL3_OOT_ROOT}/common/tests/oot_claim_stubs.cpp
  )
  set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
  target_include_directories(${target} PRIVATE
    ${EXL3_OOT_ROOT}/common/tests
    ${RADIANCE_INCLUDE_DIR}
  )
  target_link_libraries(${target} PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  set(_files "")
  foreach(_pt IN LISTS C_PLUGIN_TARGETS)
    list(APPEND _files $<TARGET_FILE:${_pt}>)
  endforeach()
  add_test(NAME ${target} COMMAND ${target} ${_files})
  set_tests_properties(${target} PROPERTIES LABELS "host;unit;fast")
endfunction()
