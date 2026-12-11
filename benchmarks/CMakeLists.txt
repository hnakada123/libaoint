# Accuracy of libaoint against an independent __float128 reference
# (tests/reference_*.hpp).  Needs GCC/Clang with libquadmath; no libint2.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES quadmath)
check_cxx_source_compiles([=[
#include <quadmath.h>
int main() { __float128 x = 2; return sqrtq(x) > 1 ? 0 : 1; }
]=] LIBAOINT_HAVE_QUADMATH)
unset(CMAKE_REQUIRED_LIBRARIES)
if(LIBAOINT_HAVE_QUADMATH)
  add_executable(accuracy_q128 accuracy_q128.cpp)
  target_include_directories(accuracy_q128 PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(accuracy_q128 PRIVATE libaoint::libaoint quadmath)
  # __float128 literals and libquadmath need the GNU dialect
  set_target_properties(accuracy_q128 PROPERTIES CXX_EXTENSIONS ON)

  # Where the error comes from (docs/accuracy.html, section "誤差の原因").
  # accuracy_rys_override replaces the library's Rys roots at link time: it
  # compiles the library's own rys_quad.cpp, with the library's options, next
  # to a quadruple-precision alternative.  It needs the static library (the
  # object file takes precedence over the archive member).
  if(NOT BUILD_SHARED_LIBS)
    add_library(accuracy_rys_override OBJECT accuracy_rys_override.cpp)
    target_include_directories(accuracy_rys_override PRIVATE
      "${PROJECT_SOURCE_DIR}/tests" "${PROJECT_SOURCE_DIR}/src/engine"
      $<TARGET_PROPERTY:libaoint,INCLUDE_DIRECTORIES>)
    target_compile_options(accuracy_rys_override PRIVATE
      $<TARGET_PROPERTY:libaoint,COMPILE_OPTIONS>)
    target_compile_definitions(accuracy_rys_override PRIVATE
      $<TARGET_PROPERTY:libaoint,COMPILE_DEFINITIONS>)
    set_target_properties(accuracy_rys_override PROPERTIES CXX_EXTENSIONS ON)

    add_executable(accuracy_cause accuracy_cause.cpp $<TARGET_OBJECTS:accuracy_rys_override>)
    target_include_directories(accuracy_cause PRIVATE
      "${PROJECT_SOURCE_DIR}/tests" "${PROJECT_SOURCE_DIR}/src/engine")
    target_link_libraries(accuracy_cause PRIVATE libaoint::libaoint quadmath)
    set_target_properties(accuracy_cause PROPERTIES CXX_EXTENSIONS ON)

    # accuracy_q128 with the replaced (mode 0) roots: its output must be the
    # same as that of accuracy_q128, which shows that the replacement itself
    # changes nothing.
    add_executable(accuracy_q128_rys_override accuracy_q128.cpp
      $<TARGET_OBJECTS:accuracy_rys_override>)
    target_include_directories(accuracy_q128_rys_override PRIVATE "${PROJECT_SOURCE_DIR}/tests")
    target_link_libraries(accuracy_q128_rys_override PRIVATE libaoint::libaoint quadmath)
    set_target_properties(accuracy_q128_rys_override PROPERTIES CXX_EXTENSIONS ON)
  endif()
else()
  message(STATUS "libaoint: __float128/libquadmath not available, accuracy_q128 disabled")
endif()

find_package(Libint2 CONFIG QUIET)
if(Libint2_FOUND)
  add_executable(bench_vs_libint2 bench_vs_libint2.cpp)
  target_link_libraries(bench_vs_libint2 PRIVATE libaoint::libaoint Libint2::cxx)

  set(QCINT_ROOT "" CACHE PATH "Optional root directory of qcint checkout (with build/libcint.so)")
  if(QCINT_ROOT AND EXISTS "${QCINT_ROOT}/build/include/cint.h")
    find_library(QCINT_LIBRARY NAMES cint PATHS "${QCINT_ROOT}/build" NO_DEFAULT_PATH)
    if(QCINT_LIBRARY)
      add_executable(bench_schwarz_3way bench_schwarz_3way.cpp)
      target_include_directories(bench_schwarz_3way PRIVATE
        "${PROJECT_SOURCE_DIR}/tests"
        "${QCINT_ROOT}/build/include"
        "${QCINT_ROOT}/include")
      target_link_libraries(bench_schwarz_3way PRIVATE
        libaoint::libaoint Libint2::cxx "${QCINT_LIBRARY}" quadmath)
      set_target_properties(bench_schwarz_3way PROPERTIES
        CXX_EXTENSIONS ON
        BUILD_RPATH "${QCINT_ROOT}/build")
    endif()
  endif()
endif()
