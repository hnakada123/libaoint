cmake_minimum_required(VERSION 3.20)

# Single source of truth for version: read from include/gtoint/config.h so
# CMake, gtointConfigVersion.cmake, gtoint.pc, and C++ macros never drift.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/gtoint/config.h" _gtoint_config_h)
string(REGEX MATCH "#define[ \t]+GTOINT_MAJOR_VERSION[ \t]+([0-9]+)" _ "${_gtoint_config_h}")
set(_gtoint_ver_major "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define[ \t]+GTOINT_MINOR_VERSION[ \t]+([0-9]+)" _ "${_gtoint_config_h}")
set(_gtoint_ver_minor "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define[ \t]+GTOINT_MICRO_VERSION[ \t]+([0-9]+)" _ "${_gtoint_config_h}")
set(_gtoint_ver_micro "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define[ \t]+GTOINT_VERSION[ \t]+\"([^\"]+)\"" _ "${_gtoint_config_h}")
set(_gtoint_ver_str "${CMAKE_MATCH_1}")
set(_gtoint_ver_calc "${_gtoint_ver_major}.${_gtoint_ver_minor}.${_gtoint_ver_micro}")
if(NOT _gtoint_ver_str STREQUAL _gtoint_ver_calc)
  message(FATAL_ERROR
    "gtoint: GTOINT_VERSION (${_gtoint_ver_str}) in include/gtoint/config.h "
    "does not match ${_gtoint_ver_calc}")
endif()

project(gtoint VERSION "${_gtoint_ver_calc}" LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(GTOINT_IS_TOP_LEVEL ON)
else()
  set(GTOINT_IS_TOP_LEVEL OFF)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(GTOINT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(GTOINT_NATIVE "Tune for the build machine (-march=native)" ${GTOINT_IS_TOP_LEVEL})
option(GTOINT_BUILD_TESTS "Build the test programs" ${GTOINT_IS_TOP_LEVEL})
option(GTOINT_BUILD_EXAMPLES "Build the examples" ${GTOINT_IS_TOP_LEVEL})
option(GTOINT_BUILD_BENCHMARKS "Build the libint2 comparison benchmark (needs libint2)" OFF)
option(GTOINT_ENABLE_HARDENING "Enable stack-protector and fortify hardening flags (GCC/Clang)" OFF)
option(GTOINT_ENABLE_WARNINGS "Enable extra compiler warnings (-Wall -Wextra)" OFF)
option(BUILD_SHARED_LIBS "Build gtoint as a shared library" OFF)
set(GTOINT_DATADIR "" CACHE PATH
    "Default directory with basis-set .g94 files (or a 'basis' subdirectory); empty = auto-detect libint2's")

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)
find_package(Threads REQUIRED)

# --------------------------------------------------------------------------
# Default basis-set library location: reuse libint2's if one is installed.
# --------------------------------------------------------------------------
if(GTOINT_DATADIR STREQUAL "")
  file(GLOB _libint_data_dirs LIST_DIRECTORIES true
       /usr/share/libint/*/basis /usr/local/share/libint/*/basis)
  if(_libint_data_dirs)
    list(SORT _libint_data_dirs COMPARE NATURAL)
    list(GET _libint_data_dirs -1 _libint_basis)
    get_filename_component(GTOINT_DATADIR_EFFECTIVE "${_libint_basis}" DIRECTORY)
  else()
    set(GTOINT_DATADIR_EFFECTIVE "${CMAKE_INSTALL_FULL_DATADIR}/gtoint")
  endif()
else()
  set(GTOINT_DATADIR_EFFECTIVE "${GTOINT_DATADIR}")
endif()
message(STATUS "gtoint: default basis data path = ${GTOINT_DATADIR_EFFECTIVE}")

# --------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------
include(src/engine/generated/generated_sources.cmake)

add_library(gtoint
  src/atom.cpp
  src/basis.cpp
  src/boys.cpp
  src/core_integrals.cpp
  src/configuration.cpp
  src/engine.cpp
  src/engine_params.cpp
  src/initialize.cpp
  src/shell.cpp
  src/shell_screening_cache.cpp
  src/slater_fit.cpp
  src/solid_harmonics.cpp
  src/engine/axis_transform.cpp
  src/engine/derivative_shift.cpp
  src/engine/df_2center.cpp
  src/engine/eri_deriv.cpp
  src/engine/eri_dispatch.cpp
  src/engine/eri_quartet.cpp
  src/engine/md_1e.cpp
  src/engine/md_eri_helpers.cpp
  src/engine/md_general.cpp
  src/engine/one_electron.cpp
  src/engine/pair_cache.cpp
  src/engine/rys_direct.cpp
  src/engine/rys_direct_deriv.cpp
  src/engine/rys_eri.cpp
  src/engine/rys_quad.cpp
  src/engine/two_body_core.cpp
  src/engine/wigner_so3.cpp
  ${GTOINT_ENGINE_GENERATED}
)
add_library(gtoint::gtoint ALIAS gtoint)

target_include_directories(gtoint
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine
)
target_compile_definitions(gtoint PRIVATE
  GTOINT_DATADIR="${GTOINT_DATADIR_EFFECTIVE}")
target_compile_features(gtoint PUBLIC cxx_std_17 PRIVATE cxx_std_20)
target_link_libraries(gtoint PUBLIC Threads::Threads)
set_target_properties(gtoint PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(gtoint PRIVATE $<$<CONFIG:Release,RelWithDebInfo>:-O3>)
  if(GTOINT_NATIVE)
    check_cxx_compiler_flag(-march=native GTOINT_HAVE_MARCH_NATIVE)
    if(GTOINT_HAVE_MARCH_NATIVE)
      target_compile_options(gtoint PRIVATE -march=native)
    endif()
  endif()
  if(GTOINT_ENABLE_WARNINGS)
    target_compile_options(gtoint PRIVATE -Wall -Wextra)
  endif()
  if(GTOINT_ENABLE_HARDENING)
    check_cxx_compiler_flag(-fstack-protector-strong GTOINT_HAVE_STACK_PROTECTOR)
    if(GTOINT_HAVE_STACK_PROTECTOR)
      target_compile_options(gtoint PRIVATE -fstack-protector-strong)
    endif()
    target_compile_definitions(gtoint PRIVATE
      $<$<NOT:$<CONFIG:Debug>>:_FORTIFY_SOURCE=2>)
  endif()
endif()

# The largest generated kernels are slow to optimize with LTO.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(${GTOINT_ENGINE_GENERATED}
    PROPERTIES COMPILE_OPTIONS "-fno-lto")
endif()

# libint2 compatibility shim: code written for libint2 links
# gtoint::libint2_compat instead of gtoint::gtoint and finds <libint2.hpp>
# and the <libint2/...> headers of include/gtoint/compat.
add_library(gtoint_libint2_compat INTERFACE)
add_library(gtoint::libint2_compat ALIAS gtoint_libint2_compat)
set_target_properties(gtoint_libint2_compat PROPERTIES EXPORT_NAME libint2_compat)
target_include_directories(gtoint_libint2_compat INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/gtoint/compat>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/gtoint/compat>)
target_link_libraries(gtoint_libint2_compat INTERFACE gtoint)

# --------------------------------------------------------------------------
# Install / export
# --------------------------------------------------------------------------
install(TARGETS gtoint gtoint_libint2_compat EXPORT gtointTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/gtoint.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/gtoint DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT gtointTargets NAMESPACE gtoint::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtoint)
include(CMakePackageConfigHelpers)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/gtointConfig.cmake
  "include(CMakeFindDependencyMacro)\n"
  "find_dependency(Threads)\n"
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/gtointTargets.cmake\")\n")
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/gtointConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/gtointConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/gtointConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtoint)

if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
  set(GTOINT_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
  set(GTOINT_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()
if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
  set(GTOINT_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
  set(GTOINT_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()
set(GTOINT_PC_LIBS_PRIVATE "${CMAKE_THREAD_LIBS_INIT}")
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gtoint.pc.in
  ${CMAKE_CURRENT_BINARY_DIR}/gtoint.pc
  @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/gtoint.pc
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# --------------------------------------------------------------------------
# Tests and examples
# --------------------------------------------------------------------------
if(GTOINT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(GTOINT_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(GTOINT_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
