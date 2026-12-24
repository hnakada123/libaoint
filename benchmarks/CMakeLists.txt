# Accuracy of libaoint against an independent __float128 reference
# (tests/reference_*.hpp).  Needs GCC/Clang with libquadmath; no libint2.
include("${PROJECT_SOURCE_DIR}/cmake/CheckQuadmath.cmake")
libaoint_check_quadmath()

if(LIBAOINT_HAVE_QUADMATH)
  add_executable(accuracy_q128 accuracy_q128.cpp)
  target_include_directories(accuracy_q128 PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(accuracy_q128 PRIVATE libaoint::libaoint quadmath)
  # __float128 literals and libquadmath need the GNU dialect
  set_target_properties(accuracy_q128 PROPERTIES CXX_EXTENSIONS ON)

  if(LIBAOINT_ENABLE_CUDA)
    add_executable(accuracy_gpu_q128 accuracy_gpu_q128.cpp)
    target_include_directories(accuracy_gpu_q128 PRIVATE "${PROJECT_SOURCE_DIR}/tests")
    target_link_libraries(accuracy_gpu_q128 PRIVATE libaoint::gpu libaoint::libaoint quadmath)
    set_target_properties(accuracy_gpu_q128 PROPERTIES CXX_EXTENSIONS ON)
  endif()

  # Where the error comes from (docs/en/accuracy.html, section 06, "Verification
  # of the Direct Rys path at high angular momentum").
  # accuracy_rys_override replaces `libaoint::engine::rys::roots_weights` at
  # link time by compiling `rys_quad.cpp` with
  # `LIBAOINT_OMIT_RYS_ROOTS_WEIGHTS_WRAPPER` alongside `accuracy_rys_override.cpp`.
  # It requires the static library so the object files precede the archive member.
  if(NOT BUILD_SHARED_LIBS)
    add_library(accuracy_rys_override OBJECT
      accuracy_rys_override.cpp
      "${PROJECT_SOURCE_DIR}/src/engine/rys_quad.cpp"
    )
    target_include_directories(accuracy_rys_override PRIVATE
      "${PROJECT_SOURCE_DIR}/tests"
      "${PROJECT_SOURCE_DIR}/src/engine"
      $<TARGET_PROPERTY:libaoint,INCLUDE_DIRECTORIES>)
    target_compile_options(accuracy_rys_override PRIVATE
      $<TARGET_PROPERTY:libaoint,COMPILE_OPTIONS>)
    target_compile_definitions(accuracy_rys_override PRIVATE
      LIBAOINT_OMIT_RYS_ROOTS_WEIGHTS_WRAPPER
      $<TARGET_PROPERTY:libaoint,COMPILE_DEFINITIONS>)
    set_target_properties(accuracy_rys_override PROPERTIES CXX_EXTENSIONS ON)

    add_executable(accuracy_cause accuracy_cause.cpp $<TARGET_OBJECTS:accuracy_rys_override>)
    target_include_directories(accuracy_cause PRIVATE
      "${PROJECT_SOURCE_DIR}/tests"
      "${PROJECT_SOURCE_DIR}/src/engine")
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
