# plugins/nemotronh_exl3/CMakeLists.txt -- Nemotron-H (nemotron_h_omni/puzzle) EXL3-V3 architecture plugin (ABI 46).

rad_add_plugin(nemotronh_exl3 architectures
  SOURCES nemotronh_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  add_executable(nemotronh_exl3_test tests/nemotronh_exl3_test.cpp)
  target_include_directories(nemotronh_exl3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(nemotronh_exl3_test PRIVATE exl3_arch_common exl3_test_headers)
  add_test(NAME nemotronh_exl3_test COMMAND nemotronh_exl3_test)
  set_tests_properties(nemotronh_exl3_test PROPERTIES LABELS "host;unit;fast")

  exl3_add_claim_test(nemotronh_exl3_claim_test tests/nemotronh_exl3_claim_test.cpp
    PLUGIN_TARGETS nemotronh_exl3)
endif()
