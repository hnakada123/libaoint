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
