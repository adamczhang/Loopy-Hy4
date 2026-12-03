# plugins/gemma4_exl3/CMakeLists.txt -- Gemma 4 dense and MoE EXL3-V3 architecture plugin (ABI 46).

rad_add_plugin(gemma4_exl3 architectures
  SOURCES gemma4_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  add_executable(gemma4_exl3_test tests/gemma4_exl3_test.cpp)
  target_include_directories(gemma4_exl3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(gemma4_exl3_test PRIVATE exl3_arch_common exl3_test_headers)
  add_test(NAME gemma4_exl3_test COMMAND gemma4_exl3_test)
  set_tests_properties(gemma4_exl3_test PROPERTIES LABELS "host;unit;fast")

  exl3_add_claim_test(gemma4_exl3_claim_test tests/gemma4_exl3_claim_test.cpp
    PLUGIN_TARGETS gemma4_exl3)

  # Token-table parity test runs when exl3i host embed objects are built in the monorepo.
  if(TARGET exl3_embed_host)
    add_executable(gemma4_exl3_embed_test
      tests/gemma4_exl3_embed_test.cpp
      $<TARGET_OBJECTS:exl3_import_c>
    )
    target_include_directories(gemma4_exl3_embed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(gemma4_exl3_embed_test PRIVATE -ffp-contract=off)
    target_link_libraries(gemma4_exl3_embed_test PRIVATE exl3_embed_host exl3_arch_common ${CMAKE_DL_LIBS} m)
    add_test(NAME gemma4_exl3_embed_test COMMAND gemma4_exl3_embed_test)
    set_tests_properties(gemma4_exl3_embed_test PROPERTIES
      LABELS "host;unit;fast"
      SKIP_RETURN_CODE 77
      ENVIRONMENT "RADIANCE_HOME=${RADIANCE_HOME}"
    )
  endif()
endif()
