cmake_minimum_required(VERSION 3.20)

# Single source of truth for version: read from include/libaoint/config.h so
# CMake, libaointConfigVersion.cmake, libaoint.pc, and C++ macros never drift.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/libaoint/config.h" _libaoint_config_h)
string(REGEX MATCH "#define[ \t]+LIBAOINT_MAJOR_VERSION[ \t]+([0-9]+)" _ "${_libaoint_config_h}")
set(_libaoint_ver_major "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define[ \t]+LIBAOINT_MINOR_VERSION[ \t]+([0-9]+)" _ "${_libaoint_config_h}")
set(_libaoint_ver_minor "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define[ \t]+LIBAOINT_MICRO_VERSION[ \t]+([0-9]+)" _ "${_libaoint_config_h}")
set(_libaoint_ver_micro "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define[ \t]+LIBAOINT_VERSION[ \t]+\"([^\"]+)\"" _ "${_libaoint_config_h}")
set(_libaoint_ver_str "${CMAKE_MATCH_1}")
set(_libaoint_ver_calc "${_libaoint_ver_major}.${_libaoint_ver_minor}.${_libaoint_ver_micro}")
if(NOT _libaoint_ver_str STREQUAL _libaoint_ver_calc)
  message(FATAL_ERROR
    "libaoint: LIBAOINT_VERSION (${_libaoint_ver_str}) in include/libaoint/config.h "
    "does not match ${_libaoint_ver_calc}")
endif()

project(libaoint VERSION "${_libaoint_ver_calc}" LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(LIBAOINT_IS_TOP_LEVEL ON)
else()
  set(LIBAOINT_IS_TOP_LEVEL OFF)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(LIBAOINT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(LIBAOINT_NATIVE "Tune for the build machine (-march=native)" ${LIBAOINT_IS_TOP_LEVEL})
option(LIBAOINT_BUILD_TESTS "Build the test programs" ${LIBAOINT_IS_TOP_LEVEL})
option(LIBAOINT_BUILD_EXAMPLES "Build the examples" ${LIBAOINT_IS_TOP_LEVEL})
option(LIBAOINT_BUILD_BENCHMARKS "Build the libint2 comparison benchmark (needs libint2)" OFF)
option(LIBAOINT_ENABLE_HARDENING "Enable stack-protector and fortify hardening flags (GCC/Clang)" OFF)
option(LIBAOINT_ENABLE_WARNINGS "Enable extra compiler warnings (-Wall -Wextra)" OFF)
option(BUILD_SHARED_LIBS "Build libaoint as a shared library" OFF)
set(LIBAOINT_DATADIR "" CACHE PATH
    "Default directory with basis-set .g94 files (or a 'basis' subdirectory); empty = auto-detect libint2's")

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)
find_package(Threads REQUIRED)

# --------------------------------------------------------------------------
# Default basis-set library location: reuse libint2's if one is installed.
# --------------------------------------------------------------------------
if(LIBAOINT_DATADIR STREQUAL "")
  file(GLOB _libint_data_dirs LIST_DIRECTORIES true
       /usr/share/libint/*/basis /usr/local/share/libint/*/basis)
  if(_libint_data_dirs)
    list(SORT _libint_data_dirs COMPARE NATURAL)
    list(GET _libint_data_dirs -1 _libint_basis)
    get_filename_component(LIBAOINT_DATADIR_EFFECTIVE "${_libint_basis}" DIRECTORY)
  else()
    set(LIBAOINT_DATADIR_EFFECTIVE "${CMAKE_INSTALL_FULL_DATADIR}/libaoint")
  endif()
else()
  set(LIBAOINT_DATADIR_EFFECTIVE "${LIBAOINT_DATADIR}")
endif()
message(STATUS "libaoint: default basis data path = ${LIBAOINT_DATADIR_EFFECTIVE}")

# --------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------
include(src/engine/generated/generated_sources.cmake)

add_library(libaoint
  src/atom.cpp
  src/basis.cpp
  src/c_api.cpp
  src/configuration.cpp
  src/context.cpp
  src/engine.cpp
  src/engine_bridge.cpp
  src/engine_params.cpp
  src/evaluator.cpp
  src/evaluator_deriv.cpp
  src/evaluator_matrix.cpp
  src/grid_potential.cpp
  src/initialize.cpp
  src/overlap_3c.cpp
  src/quartet_screener.cpp
  src/schwarz.cpp
  src/schwarz_screening.cpp
  src/shell.cpp
  src/shell_screening_cache.cpp
  src/solid_harmonics.cpp
  src/engine/axis_transform.cpp
  src/engine/derivative_shift.cpp
  src/engine/df_2center.cpp
  src/engine/engine_scratch.cpp
  src/engine/eri_deriv.cpp
  src/engine/eri_dispatch.cpp
  src/engine/eri_quartet.cpp
  src/engine/grid_potential_1e.cpp
  src/engine/md_1e.cpp
  src/engine/md_1e_nuclear.cpp
  src/engine/md_eri_helpers.cpp
  src/engine/md_general.cpp
  src/engine/one_electron.cpp
  src/engine/overlap_3c.cpp
  src/engine/pair_cache.cpp
  src/engine/rys_direct.cpp
  src/engine/rys_direct_deriv.cpp
  src/engine/rys_quad.cpp
  src/engine/schwarz_diag.cpp
  src/engine/two_body_core.cpp
  src/engine/wigner_so3.cpp
  ${LIBAOINT_ENGINE_GENERATED}
)
add_library(libaoint::libaoint ALIAS libaoint)

target_include_directories(libaoint
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine
)
target_compile_definitions(libaoint PRIVATE
  LIBAOINT_DATADIR="${LIBAOINT_DATADIR_EFFECTIVE}")
target_compile_features(libaoint PUBLIC cxx_std_17 PRIVATE cxx_std_20)
target_link_libraries(libaoint PUBLIC Threads::Threads)
# Strip the leading "lib" from OUTPUT_NAME so Unix toolchains produce
# libaoint.a / libaoint.so (-laoint) instead of liblibaoint.a.
set_target_properties(libaoint PROPERTIES
  OUTPUT_NAME aoint
  POSITION_INDEPENDENT_CODE ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(libaoint PRIVATE $<$<CONFIG:Release,RelWithDebInfo>:-O3>)
  if(LIBAOINT_NATIVE)
    check_cxx_compiler_flag(-march=native LIBAOINT_HAVE_MARCH_NATIVE)
    if(LIBAOINT_HAVE_MARCH_NATIVE)
      target_compile_options(libaoint PRIVATE -march=native)
    endif()
  endif()
  if(LIBAOINT_ENABLE_WARNINGS)
    target_compile_options(libaoint PRIVATE -Wall -Wextra)
  endif()
  if(LIBAOINT_ENABLE_HARDENING)
    check_cxx_compiler_flag(-fstack-protector-strong LIBAOINT_HAVE_STACK_PROTECTOR)
    if(LIBAOINT_HAVE_STACK_PROTECTOR)
      target_compile_options(libaoint PRIVATE -fstack-protector-strong)
    endif()
    target_compile_definitions(libaoint PRIVATE
      $<$<NOT:$<CONFIG:Debug>>:_FORTIFY_SOURCE=2>)
  endif()
endif()

# The largest generated kernels are slow to optimize with LTO.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(${LIBAOINT_ENGINE_GENERATED}
    PROPERTIES COMPILE_OPTIONS "-fno-lto")
endif()

# libint2 compatibility shim: code written for libint2 links
# libaoint::libint2_compat instead of libaoint::libaoint and finds <libint2.hpp>
# and the <libint2/...> headers of include/libaoint/compat.
add_library(libaoint_libint2_compat INTERFACE)
add_library(libaoint::libint2_compat ALIAS libaoint_libint2_compat)
set_target_properties(libaoint_libint2_compat PROPERTIES EXPORT_NAME libint2_compat)
target_include_directories(libaoint_libint2_compat INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/libaoint/compat>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/libaoint/compat>)
target_link_libraries(libaoint_libint2_compat INTERFACE libaoint)

# --------------------------------------------------------------------------
# Install / export
# --------------------------------------------------------------------------
install(TARGETS libaoint libaoint_libint2_compat EXPORT libaointTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/libaoint.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/libaoint DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT libaointTargets NAMESPACE libaoint::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libaoint)
include(CMakePackageConfigHelpers)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/libaointConfig.cmake
  "include(CMakeFindDependencyMacro)\n"
  "find_dependency(Threads)\n"
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/libaointTargets.cmake\")\n")
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/libaointConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/libaointConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/libaointConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libaoint)

if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
  set(LIBAOINT_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
  set(LIBAOINT_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()
if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
  set(LIBAOINT_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
  set(LIBAOINT_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()
set(LIBAOINT_PC_LIBS_PRIVATE "${CMAKE_THREAD_LIBS_INIT}")
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/libaoint.pc.in
  ${CMAKE_CURRENT_BINARY_DIR}/libaoint.pc
  @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libaoint.pc
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# --------------------------------------------------------------------------
# Tests and examples
# --------------------------------------------------------------------------
if(LIBAOINT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(LIBAOINT_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(LIBAOINT_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
