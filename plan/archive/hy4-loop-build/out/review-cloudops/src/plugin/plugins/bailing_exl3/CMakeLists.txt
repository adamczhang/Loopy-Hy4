# plugins/bailing_exl3/CMakeLists.txt -- Ling-3.0 / LingSante EXL3-V3 architecture plugin (ABI 46).

rad_add_plugin(bailing_exl3 architectures
  SOURCES bailing_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  add_executable(bailing_exl3_test tests/bailing_exl3_test.cpp)
  target_include_directories(bailing_exl3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(bailing_exl3_test PRIVATE exl3_arch_common exl3_test_headers)
  add_test(NAME bailing_exl3_test COMMAND bailing_exl3_test)
  set_tests_properties(bailing_exl3_test PROPERTIES LABELS "host;unit;fast")

  exl3_add_claim_test(bailing_exl3_claim_test tests/bailing_exl3_claim_test.cpp
    PLUGIN_TARGETS bailing_exl3)
endif()
