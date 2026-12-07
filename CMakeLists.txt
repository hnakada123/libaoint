cmake_minimum_required(VERSION 3.20)
project(gtoint VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(GTOINT_NATIVE "Tune for the build machine (-march=native)" ON)
option(GTOINT_BUILD_TESTS "Build the test programs" ON)
option(GTOINT_BUILD_EXAMPLES "Build the examples" ON)
option(GTOINT_BUILD_BENCHMARKS "Build the libint2 comparison benchmark (needs libint2)" OFF)
option(BUILD_SHARED_LIBS "Build gtoint as a shared library" OFF)
set(GTOINT_DATADIR "" CACHE PATH
    "Default directory with basis-set .g94 files (or a 'basis' subdirectory); empty = auto-detect libint2's")

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)

# --------------------------------------------------------------------------
# Default basis-set library location: reuse libint2's if one is installed.
# --------------------------------------------------------------------------
if(GTOINT_DATADIR STREQUAL "")
  file(GLOB _libint_data_dirs LIST_DIRECTORIES true
       /usr/share/libint/*/basis /usr/local/share/libint/*/basis)
  if(_libint_data_dirs)
    list(SORT _libint_data_dirs)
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
set(GTOINT_ENGINE_GENERATED
  src/engine/generated/md_d_kern_ph_L0.cpp
  src/engine/generated/md_d_kern_ph_L1.cpp
  src/engine/generated/md_d_kern_ph_L2.cpp
  src/engine/generated/md_d_kern_ph_L3.cpp
  src/engine/generated/md_d_kern_ph_L4.cpp
  src/engine/generated/md_d_kern_ph_L5.cpp
  src/engine/generated/md_d_kern_ph_L6.cpp
  src/engine/generated/md_d_kern_ph_L7.cpp
  src/engine/generated/md_d_kern_ph_L8.cpp
  src/engine/generated/md_d_kern_ph_pairs_00.cpp
  src/engine/generated/md_d_kern_ph_pairs_01.cpp
  src/engine/generated/md_d_kern_ph_pairs_02.cpp
  src/engine/generated/md_d_kern_ph_pairs_03.cpp
  src/engine/generated/md_d_kern_ph_pairs_04.cpp
  src/engine/generated/md_d_kern_ph_pairs_05.cpp
  src/engine/generated/md_d_kern_ph_pairs_06.cpp
  src/engine/generated/md_d_kern_ph_pairs_07.cpp
  src/engine/generated/md_d_kern_ph_pairs_08.cpp
  src/engine/generated/md_d_kern_ph_pairs_09.cpp
  src/engine/generated/md_d_kern_ph_pairs_10.cpp
  src/engine/generated/md_d_kern_ph_pairs_11.cpp
  src/engine/generated/md_d_kern_ph_pairs_12.cpp
  src/engine/generated/md_d_kern_ph_pairs_13.cpp
  src/engine/generated/md_d_kern_ph_pairs_14.cpp
  src/engine/generated/md_d_kern_ph_pairs_15.cpp
  src/engine/generated/md_f_kern_ph_L3.cpp
  src/engine/generated/md_f_kern_ph_L4.cpp
  src/engine/generated/md_f_kern_ph_L5.cpp
  src/engine/generated/md_f_kern_ph_L6.cpp
  src/engine/generated/md_f_kern_ph_L7.cpp
  src/engine/generated/md_f_kern_ph_L8_hot.cpp
  src/engine/generated/md_f_kern_ph_3122.cpp
  src/engine/generated/md_f_kern_ph_3131.cpp
  src/engine/generated/md_f_kern_ph_3222_split_driver.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_000.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_001.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_002.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_003.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_004.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_005.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_006.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_007.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_008.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_009.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_010.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_011.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_012.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_013.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_014.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_015.cpp
  src/engine/generated/md_f_kern_ph_3222_split_block_016.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L0.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L1.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L2.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L3.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L4.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L5.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L6.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L7.cpp
  src/engine/generated/md_d_kern_ph_coplanar_L8.cpp
  src/engine/generated/md_f_kern_ph_coplanar_L3.cpp
  src/engine/generated/md_f_kern_ph_coplanar_L4.cpp
  src/engine/generated/md_f_kern_ph_coplanar_L5.cpp
  src/engine/generated/md_f_kern_ph_coplanar_L6.cpp
  src/engine/generated/md_f_kern_ph_coplanar_L7.cpp
  src/engine/generated/md_f_kern_ph_coplanar_L8_hot.cpp
  src/engine/generated/md_f_kern_ph_coplanar_3122.cpp
  src/engine/generated/md_f_kern_ph_coplanar_3131.cpp
  src/engine/generated/md_f_kern_ph_coplanar_3222.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_00.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_01.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_02.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_03.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_04.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_05.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_06.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_07.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_08.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_09.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_10.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_11.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_12.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_13.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_14.cpp
  src/engine/generated/md_d_kern_ph_pairs_coplanar_15.cpp
  src/engine/generated/boys_grid_cheb_data.cpp
  src/engine/generated/rys_cheb_coeffs.cpp
)

add_library(gtoint
  src/atom.cpp
  src/basis.cpp
  src/boys.cpp
  src/core_integrals.cpp
  src/configuration.cpp
  src/engine.cpp
  src/initialize.cpp
  src/shell.cpp
  src/solid_harmonics.cpp
  src/engine/axis_transform.cpp
  src/engine/derivative_shift.cpp
  src/engine/df_2center.cpp
  src/engine/eri_quartet.cpp
  src/engine/md_1e.cpp
  src/engine/md_general.cpp
  src/engine/md_eri_helpers.cpp
  src/engine/one_electron.cpp
  src/engine/pair_cache.cpp
  src/engine/rys_direct.cpp
  src/engine/rys_eri.cpp
  src/engine/rys_quad.cpp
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
set_target_properties(gtoint PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(gtoint PRIVATE -O3)
  if(GTOINT_NATIVE)
    check_cxx_compiler_flag(-march=native GTOINT_HAVE_MARCH_NATIVE)
    if(GTOINT_HAVE_MARCH_NATIVE)
      target_compile_options(gtoint PRIVATE -march=native)
    endif()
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
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/gtointTargets.cmake\")\n")
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/gtointConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/gtointConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/gtointConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtoint)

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
