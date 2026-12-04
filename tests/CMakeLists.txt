# gtoint tests (run with `ctest --test-dir build`)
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

find_package(Threads REQUIRED)
add_executable(test_api test_api.cpp)
target_link_libraries(test_api PRIVATE gtoint::gtoint Threads::Threads)
add_test(NAME api COMMAND test_api)

# Rys roots/weights against an independent Boys function (run it after
# regenerating the Chebyshev table: python3 tools/regenerate.py --rys).
add_executable(test_rys_quadrature test_rys_quadrature.cpp)
target_include_directories(test_rys_quadrature PRIVATE ${PROJECT_SOURCE_DIR}/src/engine)
target_link_libraries(test_rys_quadrature PRIVATE gtoint::gtoint)
add_test(NAME rys_quadrature_moments COMMAND test_rys_quadrature)

add_executable(test_derivatives test_derivatives.cpp)
target_link_libraries(test_derivatives PRIVATE gtoint::gtoint)
add_test(NAME derivatives COMMAND test_derivatives)

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES quadmath)
check_cxx_source_compiles([=[
#include <quadmath.h>
int main() { __float128 x = 2; return sqrtq(x) > 1 ? 0 : 1; }
]=] GTOINT_HAVE_QUADMATH)
unset(CMAKE_REQUIRED_LIBRARIES)
if(GTOINT_HAVE_QUADMATH)
  add_executable(test_reference test_reference.cpp)
  target_include_directories(test_reference PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_reference PRIVATE gtoint::gtoint quadmath)
  set_target_properties(test_reference PROPERTIES CXX_EXTENSIONS ON)
  add_test(NAME reference_quick COMMAND test_reference --quick)
  add_test(NAME reference_full COMMAND test_reference)
  set_tests_properties(reference_full PROPERTIES LABELS long TIMEOUT 3600)
else()
  message(STATUS "gtoint: __float128/libquadmath not available, test_reference disabled")
endif()

find_package(Libint2 CONFIG QUIET)
if(Libint2_FOUND)
  message(STATUS "gtoint: libint2 ${Libint2_VERSION} found, building test_vs_libint2")
  add_executable(test_vs_libint2 test_vs_libint2.cpp)
  target_link_libraries(test_vs_libint2 PRIVATE gtoint::gtoint Libint2::cxx)
  add_test(NAME vs_libint2 COMMAND test_vs_libint2)
  set_tests_properties(vs_libint2 PROPERTIES TIMEOUT 3600)
else()
  message(STATUS "gtoint: libint2 not found, test_vs_libint2 disabled")
endif()
