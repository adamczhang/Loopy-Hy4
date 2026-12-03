# plugins/hyv4flash_exl3/CMakeLists.txt -- Tencent Hy4-flash EXL3-V3 architecture plugin (ABI 46).

rad_add_plugin(hyv4flash architectures
  SOURCES hyv4flash.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  exl3_add_claim_test(hyv4flash_claim_test tests/hyv4flash_claim_test.cpp
    PLUGIN_TARGETS hyv4flash)

  find_package(Threads REQUIRED)
  add_executable(hy4_ngram_host_test
    tests/hy4_ngram_host_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../libr4d_hy4flash/r4d_host_ngram.cpp
  )
  target_include_directories(hy4_ngram_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../libr4d_hy4flash
  )
  target_compile_options(hy4_ngram_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(hy4_ngram_host_test PRIVATE
    radiance::abi
    exl3_test_headers
    Threads::Threads
  )
  add_test(NAME hy4_ngram_host_test COMMAND hy4_ngram_host_test)
  set_tests_properties(hy4_ngram_host_test PROPERTIES LABELS "host;unit;fast")
endif()
