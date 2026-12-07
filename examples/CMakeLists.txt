add_executable(one_electron_derivatives one_electron_derivatives.cpp)
target_link_libraries(one_electron_derivatives PRIVATE libaoint::libaoint)

add_executable(two_electron_derivatives two_electron_derivatives.cpp)
target_link_libraries(two_electron_derivatives PRIVATE libaoint::libaoint)

# Written against libint2's API; compiled against libaoint via the compat shim.
add_executable(libint2_dropin libint2_dropin.cpp)
target_link_libraries(libint2_dropin PRIVATE libaoint::libint2_compat)

if(LIBAOINT_BUILD_TESTS)
  add_test(NAME example_one_electron_derivatives COMMAND one_electron_derivatives)
  add_test(NAME example_two_electron_derivatives COMMAND two_electron_derivatives)
  add_test(NAME example_libint2_dropin COMMAND libint2_dropin)
endif()
