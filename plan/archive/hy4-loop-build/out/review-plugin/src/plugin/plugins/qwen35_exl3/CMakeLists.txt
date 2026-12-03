# plugins/qwen35_exl3/CMakeLists.txt -- Qwen3.5 dense and MoE EXL3-V3 architecture plugins (ABI 46).

rad_add_plugin(qwen35_exl3 architectures
  SOURCES qwen35_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

rad_add_plugin(qwen35moe_exl3 architectures
  SOURCES qwen35moe_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  add_executable(qwen35_exl3_test tests/qwen35_exl3_test.cpp)
  target_include_directories(qwen35_exl3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(qwen35_exl3_test PRIVATE exl3_arch_common exl3_test_headers)
  add_test(NAME qwen35_exl3_test COMMAND qwen35_exl3_test)
  set_tests_properties(qwen35_exl3_test PROPERTIES LABELS "host;unit;fast")

  exl3_add_claim_test(qwen35_exl3_claim_test tests/qwen35_exl3_claim_test.cpp
    PLUGIN_TARGETS qwen35_exl3 qwen35moe_exl3)
endif()
