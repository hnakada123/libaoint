cmake_minimum_required(VERSION 3.20)
project(liberi VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(LIBERI_NATIVE "Tune for the build machine (-march=native)" ON)
option(LIBERI_BUILD_TESTS "Build the test programs" ON)
option(LIBERI_BUILD_EXAMPLES "Build the examples" ON)
option(LIBERI_BUILD_BENCHMARKS "Build the libint2 comparison benchmark (needs libint2)" OFF)
option(BUILD_SHARED_LIBS "Build liberi as a shared library" OFF)
set(LIBERI_DATADIR "" CACHE PATH
    "Default directory with basis-set .g94 files (or a 'basis' subdirectory); empty = auto-detect libint2's")

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)

# --------------------------------------------------------------------------
# Default basis-set library location: reuse libint2's if one is installed.
# --------------------------------------------------------------------------
if(LIBERI_DATADIR STREQUAL "")
  file(GLOB _libint_data_dirs LIST_DIRECTORIES true
       /usr/share/libint/*/basis /usr/local/share/libint/*/basis)
  if(_libint_data_dirs)
    list(SORT _libint_data_dirs)
    list(GET _libint_data_dirs -1 _libint_basis)
    get_filename_component(LIBERI_DATADIR_EFFECTIVE "${_libint_basis}" DIRECTORY)
  else()
    set(LIBERI_DATADIR_EFFECTIVE "${CMAKE_INSTALL_FULL_DATADIR}/liberi")
  endif()
else()
  set(LIBERI_DATADIR_EFFECTIVE "${LIBERI_DATADIR}")
endif()
message(STATUS "liberi: default basis data path = ${LIBERI_DATADIR_EFFECTIVE}")

# --------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------
set(LIBERI_KAGAMI_GENERATED
  src/kagami/generated/md_d_kern_ph_L0.cpp
  src/kagami/generated/md_d_kern_ph_L1.cpp
  src/kagami/generated/md_d_kern_ph_L2.cpp
  src/kagami/generated/md_d_kern_ph_L3.cpp
  src/kagami/generated/md_d_kern_ph_L4.cpp
  src/kagami/generated/md_d_kern_ph_L5.cpp
  src/kagami/generated/md_d_kern_ph_L6.cpp
  src/kagami/generated/md_d_kern_ph_L7.cpp
  src/kagami/generated/md_d_kern_ph_L8.cpp
  src/kagami/generated/md_d_kern_ph_pairs.cpp
  src/kagami/generated/md_f_kern_ph_L3.cpp
  src/kagami/generated/md_f_kern_ph_L4.cpp
  src/kagami/generated/md_f_kern_ph_L5.cpp
  src/kagami/generated/md_f_kern_ph_L6.cpp
  src/kagami/generated/md_f_kern_ph_L7.cpp
  src/kagami/generated/md_f_kern_ph_L8_hot.cpp
  src/kagami/generated/md_f_kern_ph_3122.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_driver.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_000.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_001.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_002.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_003.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_004.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_005.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_006.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_007.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_008.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_009.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_010.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_011.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_012.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_013.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_014.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_015.cpp
  src/kagami/generated/md_f_kern_ph_3222_split_block_016.cpp
  src/kagami/generated/phmd_rotate_back_spd.cpp
  src/kagami/generated/rys_cheb_coeffs.cpp
)

add_library(liberi
  src/atom.cpp
  src/basis.cpp
  src/engine.cpp
  src/shell.cpp
  src/solid_harmonics.cpp
  src/kagami/derivative_shift.cpp
  src/kagami/eri_quartet.cpp
  src/kagami/md_eri_helpers.cpp
  src/kagami/rys_eri.cpp
  src/kagami/rys_quad.cpp
  ${LIBERI_KAGAMI_GENERATED}
)
add_library(liberi::liberi ALIAS liberi)

target_include_directories(liberi
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kagami
)
target_compile_definitions(liberi PRIVATE
  LIBERI_DATADIR="${LIBERI_DATADIR_EFFECTIVE}")
set_target_properties(liberi PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(liberi PRIVATE -O3)
  if(LIBERI_NATIVE)
    check_cxx_compiler_flag(-march=native LIBERI_HAVE_MARCH_NATIVE)
    if(LIBERI_HAVE_MARCH_NATIVE)
      target_compile_options(liberi PRIVATE -march=native)
    endif()
  endif()
endif()

# The largest generated kernels are slow to optimize with LTO.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(${LIBERI_KAGAMI_GENERATED}
    PROPERTIES COMPILE_OPTIONS "-fno-lto")
endif()

# --------------------------------------------------------------------------
# Install / export
# --------------------------------------------------------------------------
install(TARGETS liberi EXPORT liberiTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/liberi.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/liberi DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT liberiTargets NAMESPACE liberi::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/liberi)
include(CMakePackageConfigHelpers)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/liberiConfig.cmake
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/liberiTargets.cmake\")\n")
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/liberiConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/liberiConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/liberiConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/liberi)

# --------------------------------------------------------------------------
# Tests and examples
# --------------------------------------------------------------------------
if(LIBERI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(LIBERI_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(LIBERI_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
