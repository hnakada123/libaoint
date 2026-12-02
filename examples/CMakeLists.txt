add_executable(two_electron_derivatives two_electron_derivatives.cpp)
target_link_libraries(two_electron_derivatives PRIVATE liberi::liberi)

# Written against libint2's API; compiled against liberi via the compat shim.
add_executable(libint2_dropin libint2_dropin.cpp)
target_include_directories(libint2_dropin BEFORE PRIVATE
  ${PROJECT_SOURCE_DIR}/include/liberi/compat)
target_link_libraries(libint2_dropin PRIVATE liberi::liberi)

if(LIBERI_BUILD_TESTS)
  add_test(NAME example_two_electron_derivatives COMMAND two_electron_derivatives)
  add_test(NAME example_libint2_dropin COMMAND libint2_dropin)
endif()
