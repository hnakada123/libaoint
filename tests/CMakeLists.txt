# libaoint tests (run with `ctest --test-dir build`)
#
#   test_api          libint2-style API behaviour
#   test_rys_quadrature  Rys roots/weights: moments vs an independent
#                     Boys function (ctest name rys_quadrature_moments)
#   test_derivatives  finite differences of the analytic derivatives,
#                     translational invariance, permutational symmetry
#                     (two-electron and one-electron integrals)
#   test_reference    comparison with an independent __float128
#                     McMurchie-Davidson reference (GCC/Clang + libquadmath),
#                     two-electron (reference_eri.hpp) and one-electron
#                     (reference_1e.hpp)
#   test_vs_libint2   element-by-element comparison with the real libint2
#                     (only when libint2 is found)
#   test_libint2_api  libint2 API conformance: one source, written against
#                     <libint2.hpp> / namespace libint2 only, built against
#                     libaoint's shim (ctest name libint2_api) and, when
#                     libint2 is found, against the real libint2 as well
#                     (test_libint2_api_reference, ctest name
#                     libint2_api_reference), which is what shows that the
#                     expected values are libint2's behaviour

find_package(Threads REQUIRED)

add_executable(test_api test_api.cpp)
target_link_libraries(test_api PRIVATE libaoint::libaoint Threads::Threads)
add_test(NAME api COMMAND test_api)

add_executable(test_security test_security.cpp)
target_link_libraries(test_security PRIVATE libaoint::libaoint Threads::Threads)
add_test(NAME security COMMAND test_security)

# Rys roots/weights against an independent Boys function (run it after
# regenerating the Chebyshev table: python3 tools/regenerate.py --rys).
add_executable(test_rys_quadrature test_rys_quadrature.cpp)
target_include_directories(test_rys_quadrature PRIVATE ${PROJECT_SOURCE_DIR}/src/engine)
target_link_libraries(test_rys_quadrature PRIVATE libaoint::libaoint)
add_test(NAME rys_quadrature_moments COMMAND test_rys_quadrature)

add_executable(test_derivatives test_derivatives.cpp)
target_link_libraries(test_derivatives PRIVATE libaoint::libaoint)
add_test(NAME derivatives COMMAND test_derivatives)

add_executable(test_c_api test_c_api.c)
target_link_libraries(test_c_api PRIVATE libaoint::libaoint)
if(NOT MSVC)
  target_link_libraries(test_c_api PRIVATE m)
endif()
set_target_properties(test_c_api PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_c_api PRIVATE -Wall -Wextra -Werror)
endif()
add_test(NAME c_api COMMAND test_c_api)

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES quadmath)
check_cxx_source_compiles([=[
#include <quadmath.h>
int main() { __float128 x = 2; return sqrtq(x) > 1 ? 0 : 1; }
]=] LIBAOINT_HAVE_QUADMATH)
unset(CMAKE_REQUIRED_LIBRARIES)

add_executable(test_extensions test_extensions.cpp)
target_include_directories(test_extensions PRIVATE ${PROJECT_SOURCE_DIR}/src/engine)
target_link_libraries(test_extensions PRIVATE libaoint::libaoint)
if(LIBAOINT_NATIVE AND LIBAOINT_HAVE_MARCH_NATIVE)
  target_compile_options(test_extensions PRIVATE -march=native)
elseif(MSVC AND LIBAOINT_NATIVE AND LIBAOINT_HAVE_ARCH_AVX2)
  target_compile_options(test_extensions PRIVATE /arch:AVX2)
endif()
if(LIBAOINT_HAVE_QUADMATH)
  target_compile_definitions(test_extensions PRIVATE LIBAOINT_TEST_HAVE_QUADMATH)
  target_link_libraries(test_extensions PRIVATE quadmath)
  set_target_properties(test_extensions PROPERTIES CXX_EXTENSIONS ON)
endif()
add_test(NAME extensions COMMAND test_extensions)

add_executable(test_evaluator test_evaluator.cpp)
target_link_libraries(test_evaluator PRIVATE libaoint::libaoint Threads::Threads)
set_target_properties(test_evaluator PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_evaluator PRIVATE -Wall -Wextra -Werror)
endif()
add_test(NAME evaluator COMMAND test_evaluator)

add_executable(test_schwarz test_schwarz.cpp)
target_link_libraries(test_schwarz PRIVATE libaoint::libaoint Threads::Threads)
set_target_properties(test_schwarz PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_schwarz PRIVATE -Wall -Wextra -Werror)
endif()
add_test(NAME schwarz COMMAND test_schwarz)

if(LIBAOINT_HAVE_QUADMATH)
  add_executable(test_reference test_reference.cpp)
  target_link_libraries(test_reference PRIVATE libaoint::libaoint quadmath)
  set_target_properties(test_reference PROPERTIES CXX_EXTENSIONS ON)
  add_test(NAME reference_quick COMMAND test_reference --quick)
  add_test(NAME reference_full COMMAND test_reference)
  set_tests_properties(reference_full PROPERTIES LABELS long TIMEOUT 3600)
else()
  message(STATUS "libaoint: __float128/libquadmath not available, test_reference disabled")
endif()

# libint2 API conformance test, against the shim: libaoint::libint2_compat puts
# the shim's directory on the include path, where it is found before the
# system directories, so <libint2.hpp> is libaoint's even where the real
# libint2 is installed.  The second run checks, in a process of its own, what
# has to happen before the first Engine is made.
set(LIBAOINT_LIBINT2_API_TEST_SOURCES
  test_libint2_api.cpp
  test_libint2_api_engine.cpp
  test_libint2_api_utilities.cpp
)

add_executable(test_libint2_api ${LIBAOINT_LIBINT2_API_TEST_SOURCES})
target_link_libraries(test_libint2_api PRIVATE libaoint::libint2_compat)
add_test(NAME libint2_api COMMAND test_libint2_api)
add_test(NAME libint2_api_gaussian_ordering COMMAND test_libint2_api gaussian-ordering)

find_package(Libint2 CONFIG QUIET)
if(Libint2_FOUND)
  message(STATUS "libaoint: libint2 ${Libint2_VERSION} found, building test_vs_libint2 "
                 "and test_libint2_api_reference")
  add_executable(test_vs_libint2 test_vs_libint2.cpp)
  target_link_libraries(test_vs_libint2 PRIVATE libaoint::libaoint Libint2::cxx)
  if(LIBAOINT_HAVE_QUADMATH)
    # disagreements with libint2 are settled with test_reference's reference
    target_compile_definitions(test_vs_libint2 PRIVATE LIBAOINT_TEST_HAVE_QUADMATH)
    target_link_libraries(test_vs_libint2 PRIVATE quadmath)
    set_target_properties(test_vs_libint2 PROPERTIES CXX_EXTENSIONS ON)
  endif()
  add_test(NAME vs_libint2 COMMAND test_vs_libint2)
  set_tests_properties(vs_libint2 PROPERTIES TIMEOUT 3600)

  # The same sources against the real libint2: nothing of libaoint is used.
  add_executable(test_libint2_api_reference ${LIBAOINT_LIBINT2_API_TEST_SOURCES})
  target_link_libraries(test_libint2_api_reference PRIVATE Libint2::cxx)
  add_test(NAME libint2_api_reference COMMAND test_libint2_api_reference)
  add_test(NAME libint2_api_reference_gaussian_ordering
           COMMAND test_libint2_api_reference gaussian-ordering)
else()
  message(STATUS "libaoint: libint2 not found, test_vs_libint2 and "
                 "test_libint2_api_reference disabled")
endif()
