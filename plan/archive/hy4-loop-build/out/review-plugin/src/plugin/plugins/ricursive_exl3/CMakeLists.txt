# plugins/ricursive_exl3/CMakeLists.txt -- Ricursive (Ripple-65B-Preview) EXL3-V3 architecture plugin (ABI 46).

rad_add_plugin(ricursive_exl3 architectures
  SOURCES ricursive_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  add_executable(ricursive_exl3_test tests/ricursive_exl3_test.cpp)
  target_include_directories(ricursive_exl3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ricursive_exl3_test PRIVATE exl3_arch_common exl3_test_headers)
  add_test(NAME ricursive_exl3_test COMMAND ricursive_exl3_test)
  set_tests_properties(ricursive_exl3_test PROPERTIES LABELS "host;unit;fast")

  exl3_add_claim_test(ricursive_exl3_claim_test tests/ricursive_exl3_claim_test.cpp
    PLUGIN_TARGETS ricursive_exl3)
endif()
