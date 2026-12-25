cmake_minimum_required(VERSION 3.20)

# Single source of truth for version: read from include/libaoint/config.h so
# CMake, libaointConfigVersion.cmake, libaoint.pc, and C++ macros never drift.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/libaoint/config.h" _libaoint_config_h)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/include/libaoint/config.h")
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
option(LIBAOINT_ENABLE_AVX512 "Enable explicit AVX-512 compiler flags (-mavx512f -mavx512dq -mavx512vl) on x86_64" OFF)
option(LIBAOINT_ENABLE_CUDA "Build the CUDA GPU backend library (libaoint::gpu)" OFF)
option(LIBAOINT_BUILD_TESTS "Build the test programs" ${LIBAOINT_IS_TOP_LEVEL})
option(LIBAOINT_BUILD_EXAMPLES "Build the examples" ${LIBAOINT_IS_TOP_LEVEL})
option(LIBAOINT_BUILD_BENCHMARKS "Build the quadruple-precision accuracy checks (need libquadmath)" OFF)
option(LIBAOINT_ENABLE_HARDENING "Enable compiler/linker hardening and stdlib bounds assertions" ON)
option(LIBAOINT_ENABLE_WARNINGS "Enable extra compiler warnings (-Wall -Wextra)" OFF)
option(LIBAOINT_SANITIZE_GENERATED "Instrument generated PH+MD kernel TUs when sanitizers are active" OFF)
option(LIBAOINT_AUTODETECT_LIBINT_DATADIR "Auto-detect system libint2 basis directory (/usr/share/libint) when LIBAOINT_DATADIR is empty" ON)
option(BUILD_SHARED_LIBS "Build libaoint as a shared library" OFF)
set(LIBAOINT_DATADIR "" CACHE PATH
    "Default directory with basis-set .g94 files (or a 'basis' subdirectory); empty = auto-detect system libint2's")

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(CheckLinkerFlag)
find_package(Threads REQUIRED)

# --------------------------------------------------------------------------
# Default basis-set library location: reuse system libint2's if enabled.
# --------------------------------------------------------------------------
if(LIBAOINT_DATADIR STREQUAL "")
  set(_libint_data_dirs "")
  if(LIBAOINT_AUTODETECT_LIBINT_DATADIR)
    file(GLOB _libint_data_dirs LIST_DIRECTORIES true
         /usr/share/libint/*/basis)
  endif()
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
string(REPLACE "\\" "\\\\" _libaoint_datadir_escaped "${LIBAOINT_DATADIR_EFFECTIVE}")
string(REPLACE "\"" "\\\"" _libaoint_datadir_escaped "${_libaoint_datadir_escaped}")
message(STATUS "libaoint: default basis data path = ${LIBAOINT_DATADIR_EFFECTIVE}")

# --------------------------------------------------------------------------
# Probe compiler / linker capabilities once
# --------------------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    check_cxx_compiler_flag(-fno-slp-vectorize LIBAOINT_HAVE_NO_SLP_VECTORIZE)
  endif()
  if(LIBAOINT_NATIVE)
    check_cxx_compiler_flag(-march=native LIBAOINT_HAVE_MARCH_NATIVE)
  endif()
  if(LIBAOINT_ENABLE_AVX512 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$")
    check_cxx_compiler_flag("-mavx512f -mavx512dq -mavx512vl" LIBAOINT_HAVE_AVX512_FLAGS)
  endif()
  if(LIBAOINT_ENABLE_HARDENING)
    check_cxx_compiler_flag(-fstack-protector-strong LIBAOINT_HAVE_STACK_PROTECTOR)
    check_cxx_compiler_flag(-fstack-clash-protection LIBAOINT_HAVE_STACK_CLASH_PROTECTION)
    check_cxx_compiler_flag(-fcf-protection=full LIBAOINT_HAVE_CF_PROTECTION)
    check_cxx_compiler_flag("-O2 -Wp,-U_FORTIFY_SOURCE,-D_FORTIFY_SOURCE=3" LIBAOINT_HAVE_FORTIFY3)
    check_cxx_source_compiles(
      "#include <cstddef>\n#if !defined(_LIBCPP_VERSION)\n#error not libc++\n#endif\nint main() { return 0; }\n"
      LIBAOINT_USING_LIBCXX)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      check_linker_flag(CXX "-Wl,-z,relro,-z,now" LIBAOINT_HAVE_LD_RELRO_NOW)
      check_linker_flag(CXX "-Wl,-z,noexecstack" LIBAOINT_HAVE_LD_NOEXECSTACK)
    endif()
  endif()
elseif(MSVC)
  if(LIBAOINT_ENABLE_AVX512 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$")
    check_cxx_compiler_flag(/arch:AVX512 LIBAOINT_HAVE_ARCH_AVX512)
  elseif(LIBAOINT_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|i[3-6]86|x86)$")
    check_cxx_compiler_flag(/arch:AVX2 LIBAOINT_HAVE_ARCH_AVX2)
  endif()
  if(LIBAOINT_ENABLE_HARDENING)
    check_cxx_compiler_flag(/GS LIBAOINT_HAVE_MSVC_GS)
    check_cxx_compiler_flag(/sdl LIBAOINT_HAVE_MSVC_SDL)
    check_cxx_compiler_flag(/guard:cf LIBAOINT_HAVE_MSVC_GUARD_CF)
    check_linker_flag(CXX /DYNAMICBASE LIBAOINT_HAVE_LD_DYNAMICBASE)
    check_linker_flag(CXX /NXCOMPAT LIBAOINT_HAVE_LD_NXCOMPAT)
    check_linker_flag(CXX /CETCOMPAT LIBAOINT_HAVE_LD_CETCOMPAT)
  endif()
endif()

function(_libaoint_apply_common_cxx_flags tgt)
  target_compile_features(${tgt} PRIVATE cxx_std_20)
  set_target_properties(${tgt} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${tgt} PRIVATE $<$<CONFIG:Release,RelWithDebInfo>:-O3>)
    if(LIBAOINT_NATIVE AND LIBAOINT_HAVE_MARCH_NATIVE)
      target_compile_options(${tgt} PRIVATE -march=native)
    endif()
    if(LIBAOINT_ENABLE_AVX512 AND LIBAOINT_HAVE_AVX512_FLAGS)
      target_compile_options(${tgt} PRIVATE -mavx512f -mavx512dq -mavx512vl)
    endif()
    if(LIBAOINT_ENABLE_WARNINGS)
      target_compile_options(${tgt} PRIVATE -Wall -Wextra)
    endif()
    if(LIBAOINT_ENABLE_HARDENING)
      target_compile_definitions(${tgt} PRIVATE _GLIBCXX_ASSERTIONS)
      if(LIBAOINT_USING_LIBCXX)
        target_compile_definitions(${tgt} PRIVATE _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST)
      endif()
      if(LIBAOINT_HAVE_STACK_PROTECTOR)
        target_compile_options(${tgt} PRIVATE -fstack-protector-strong)
      endif()
      if(LIBAOINT_HAVE_STACK_CLASH_PROTECTION)
        target_compile_options(${tgt} PRIVATE -fstack-clash-protection)
      endif()
      if(LIBAOINT_HAVE_CF_PROTECTION)
        target_compile_options(${tgt} PRIVATE -fcf-protection=full)
      endif()
      if(LIBAOINT_HAVE_FORTIFY3)
        target_compile_options(${tgt} PRIVATE
          "$<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>:-Wp,-U_FORTIFY_SOURCE,-D_FORTIFY_SOURCE=3>")
      endif()
    endif()
  elseif(MSVC)
    target_compile_definitions(${tgt} PRIVATE __restrict__=__restrict)
    target_compile_options(${tgt} PRIVATE /utf-8)
    if(LIBAOINT_ENABLE_AVX512 AND LIBAOINT_HAVE_ARCH_AVX512)
      target_compile_options(${tgt} PRIVATE /arch:AVX512)
    elseif(LIBAOINT_NATIVE AND LIBAOINT_HAVE_ARCH_AVX2)
      target_compile_options(${tgt} PRIVATE /arch:AVX2)
    endif()
    if(LIBAOINT_ENABLE_WARNINGS)
      target_compile_options(${tgt} PRIVATE /W4)
    endif()
    if(LIBAOINT_ENABLE_HARDENING)
      if(LIBAOINT_HAVE_MSVC_GS)
        target_compile_options(${tgt} PRIVATE /GS)
      endif()
      if(LIBAOINT_HAVE_MSVC_SDL)
        target_compile_options(${tgt} PRIVATE /sdl)
      endif()
      if(LIBAOINT_HAVE_MSVC_GUARD_CF)
        target_compile_options(${tgt} PRIVATE /guard:cf)
      endif()
    endif()
  endif()
endfunction()

# --------------------------------------------------------------------------
# Internal OBJECT libraries (compiled once with hidden visibility; embedded
# into `libaoint` via $<TARGET_OBJECTS:...> so they never leak into exports)
# --------------------------------------------------------------------------
include(src/engine/generated/generated_sources.cmake)

add_library(libaoint_generated_obj OBJECT
  ${LIBAOINT_ENGINE_GENERATED}
)
target_include_directories(libaoint_generated_obj PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/src/engine
)
_libaoint_apply_common_cxx_flags(libaoint_generated_obj)
set_target_properties(libaoint_generated_obj PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # Large auto-generated PH+MD kernel shards are expensive under LTO / debug info.
  target_compile_options(libaoint_generated_obj PRIVATE -fno-lto -g0)
  if(LIBAOINT_HAVE_NO_SLP_VECTORIZE)
    # Generated PH+MD kernels are already explicitly vectorized via PhmdSimd,
    # and LLVM's SLP vectorizer miscompiles or crashes on horizontal reductions
    # over the portable scalar Vec4d fallback (`LIBAOINT_NATIVE=OFF`).
    target_compile_options(libaoint_generated_obj PRIVATE -fno-slp-vectorize)
  endif()
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _libaoint_cfg_upper)
  set(_libaoint_active_cxx_flags "${CMAKE_CXX_FLAGS}")
  if(_libaoint_cfg_upper AND DEFINED CMAKE_CXX_FLAGS_${_libaoint_cfg_upper})
    string(APPEND _libaoint_active_cxx_flags " ${CMAKE_CXX_FLAGS_${_libaoint_cfg_upper}}")
  endif()
  foreach(_cfg_name IN LISTS CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${_cfg_name}" _cfg_up)
    if(DEFINED CMAKE_CXX_FLAGS_${_cfg_up})
      string(APPEND _libaoint_active_cxx_flags " ${CMAKE_CXX_FLAGS_${_cfg_up}}")
    endif()
  endforeach()
  if(_libaoint_active_cxx_flags MATCHES "-fsanitize=")
    if(LIBAOINT_SANITIZE_GENERATED)
      target_compile_options(libaoint_generated_obj PRIVATE -O1)
    else()
      target_compile_options(libaoint_generated_obj PRIVATE -fno-sanitize=all)
    endif()
  endif()
elseif(MSVC)
  target_compile_options(libaoint_generated_obj PRIVATE /bigobj)
endif()

add_library(libaoint_engine_obj OBJECT
  src/engine/axis_transform.cpp
  src/engine/contraction_kernels.cpp
  src/engine/derivative_shift.cpp
  src/engine/df_2center.cpp
  src/engine/df_3center.cpp
  src/engine/df_hermite_common.cpp
  src/engine/engine_scratch.cpp
  src/engine/eri_deriv.cpp
  src/engine/eri_dispatch.cpp
  src/engine/eri_hermite_ss_deriv.cpp
  src/engine/eri_quartet.cpp
  src/engine/grid_potential_1e.cpp
  src/engine/md_1e.cpp
  src/engine/md_1e_nuclear.cpp
  src/engine/md_1e_opvop.cpp
  src/engine/md_eri_helpers.cpp
  src/engine/md_general.cpp
  src/engine/one_electron.cpp
  src/engine/overlap_3c.cpp
  src/engine/pair_cache.cpp
  src/engine/rys_df_3center.cpp
  src/engine/rys_direct.cpp
  src/engine/rys_direct_deriv.cpp
  src/engine/rys_quad.cpp
  src/engine/schwarz_diag.cpp
  src/engine/two_body_core.cpp
  src/engine/wigner_so3.cpp
)
target_include_directories(libaoint_engine_obj PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/src/engine
)
_libaoint_apply_common_cxx_flags(libaoint_engine_obj)
set_target_properties(libaoint_engine_obj PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)

# --------------------------------------------------------------------------
# Public library (`libaoint`)
# --------------------------------------------------------------------------
add_library(libaoint
  src/atom.cpp
  src/basis.cpp
  src/c_api.cpp
  src/c_api_evaluator.cpp
  src/configuration.cpp
  src/context.cpp
  src/contraction.cpp
  src/deriv_map.cpp
  src/elements.cpp
  src/engine.cpp
  src/engine_bridge.cpp
  src/engine_params.cpp
  src/evaluator.cpp
  src/evaluator_deriv.cpp
  src/evaluator_matrix.cpp
  src/gpu_table_bridge.cpp
  src/grid_potential.cpp
  src/initialize.cpp
  src/overlap_3c.cpp
  src/quartet_screener.cpp
  src/schwarz.cpp
  src/schwarz_screening.cpp
  src/shell.cpp
  src/shell_screening_cache.cpp
  src/shellpair.cpp
  src/solid_harmonics.cpp
  src/workspace.cpp
  $<TARGET_OBJECTS:libaoint_engine_obj>
  $<TARGET_OBJECTS:libaoint_generated_obj>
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
  LIBAOINT_DATADIR="${_libaoint_datadir_escaped}")
if(WIN32 AND BUILD_SHARED_LIBS)
  target_compile_definitions(libaoint PRIVATE LIBAOINT_SHARED_BUILD)
endif()
_libaoint_apply_common_cxx_flags(libaoint)
target_compile_features(libaoint PUBLIC cxx_std_17 PRIVATE cxx_std_20)
target_link_libraries(libaoint PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND LIBAOINT_ENABLE_HARDENING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  if(LIBAOINT_HAVE_LD_RELRO_NOW)
    target_link_options(libaoint PRIVATE "-Wl,-z,relro,-z,now")
  endif()
  if(LIBAOINT_HAVE_LD_NOEXECSTACK)
    target_link_options(libaoint PRIVATE "-Wl,-z,noexecstack")
  endif()
elseif(MSVC AND LIBAOINT_ENABLE_HARDENING)
  if(LIBAOINT_HAVE_MSVC_GUARD_CF)
    target_link_options(libaoint PRIVATE /GUARD:CF)
  endif()
  if(LIBAOINT_HAVE_LD_DYNAMICBASE)
    target_link_options(libaoint PRIVATE /DYNAMICBASE)
  endif()
  if(LIBAOINT_HAVE_LD_NXCOMPAT)
    target_link_options(libaoint PRIVATE /NXCOMPAT)
  endif()
  if(LIBAOINT_HAVE_LD_CETCOMPAT)
    target_link_options(libaoint PRIVATE /CETCOMPAT)
  endif()
endif()

# Strip the leading "lib" from OUTPUT_NAME so Unix toolchains produce
# libaoint.a / libaoint.so (-laoint) instead of liblibaoint.a.
set_target_properties(libaoint PROPERTIES
  OUTPUT_NAME aoint
  VISIBILITY_INLINES_HIDDEN ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR})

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
# Optional CUDA GPU backend (`libaoint_gpu` / `libaoint::gpu`)
# --------------------------------------------------------------------------
set(_libaoint_install_targets libaoint libaoint_libint2_compat)
if(LIBAOINT_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    execute_process(
      COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE _libaoint_nv_cc
      ERROR_QUIET
      RESULT_VARIABLE _libaoint_nv_res
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_libaoint_nv_res EQUAL 0 AND NOT _libaoint_nv_cc STREQUAL "")
      string(REGEX REPLACE "\r?\n" ";" _libaoint_nv_cc_list "${_libaoint_nv_cc}")
      set(_libaoint_detected_archs "")
      foreach(_cc IN LISTS _libaoint_nv_cc_list)
        string(STRIP "${_cc}" _cc_s)
        string(REPLACE "." "" _arch "${_cc_s}")
        if(_arch MATCHES "^[0-9]+$")
          list(APPEND _libaoint_detected_archs "${_arch}")
        endif()
      endforeach()
      list(REMOVE_DUPLICATES _libaoint_detected_archs)
      if(_libaoint_detected_archs)
        set(CMAKE_CUDA_ARCHITECTURES "${_libaoint_detected_archs}" CACHE STRING "CUDA architectures" FORCE)
      endif()
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
    endif()
  endif()

  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(libaoint_gpu
    src/gpu/api/c_api_gpu.cpp
    src/gpu/api/c_api_gpu_device.cpp
    src/gpu/api/c_api_gpu_df.cpp
    src/gpu/api/c_api_gpu_fock.cpp
    src/gpu/api/device_api.cu
    src/gpu/api/matrix_eval.cu
    src/gpu/api/options_api.cu
    src/gpu/core/ao_transform.cu
    src/gpu/core/device_tables.cu
    src/gpu/core/e_tilde_cache.cu
    src/gpu/core/linalg.cu
    src/gpu/core/quartet_screening.cu
    src/gpu/core/workspace_gpu.cu
    src/gpu/df/df_2c.cu
    src/gpu/df/df_3c_d0.cu
    src/gpu/df/df_3c_d0_gemm.cu
    src/gpu/df/df_3c_d0_hermite.cu
    src/gpu/df/df_3c_d0_md_low_l.cu
    src/gpu/df/df_3c_d0_md_stream.cu
    src/gpu/df/df_3c_deriv.cu
    src/gpu/df/df_contraction.cu
    src/gpu/df/df_cphf_deriv1.cu
    src/gpu/df/df_half_transform.cu
    src/gpu/df/df_hermite_j.cu
    src/gpu/df/df_mo_deriv.cu
    src/gpu/df/df_mo_rik.cu
    src/gpu/df/df_rij_batch.cu
    src/gpu/df/df_rik_deriv1.cu
    src/gpu/eri4c/cphf_deriv1.cu
    src/gpu/eri4c/cphf_deriv1_vjp.cu
    src/gpu/eri4c/deriv1.cu
    src/gpu/eri4c/deriv1_hermite.cu
    src/gpu/eri4c/deriv2.cu
    src/gpu/eri4c/deriv2_hermite.cu
    src/gpu/eri4c/eri4c_block_d0.cu
    src/gpu/eri4c/eri4c_block_d0_gemm.cu
    src/gpu/eri4c/eri4c_block_d0_hermite_large.cu
    src/gpu/eri4c/eri4c_block_d0_hermite_tiled.cu
    src/gpu/eri4c/eri4c_block_d0_md.cu
    src/gpu/eri4c/eri4c_block_deriv.cu
    src/gpu/eri4c/eri4c_mo_transform.cu
    src/gpu/eri4c/fock.cu
    src/gpu/eri4c/fock_hermite.cu
    src/gpu/general_2body/general_2body_2c.cu
    src/gpu/general_2body/general_2body_3c_block.cu
    src/gpu/general_2body/general_2body_3c_cphf.cu
    src/gpu/general_2body/general_2body_3c_mo_deriv.cu
    src/gpu/general_2body/general_2body_3c_mo_rik.cu
    src/gpu/general_2body/general_2body_3c_rij_deriv.cu
    src/gpu/general_2body/general_2body_4c_block.cu
    src/gpu/general_2body/general_2body_4c_cphf.cu
    src/gpu/general_2body/general_2body_4c_fock_deriv.cu
    src/gpu/general_2body/general_2body_4c_mo.cu
    src/gpu/general_2body/schwarz_gpu.cu
    src/gpu/grid/grid_potential.cu
    src/gpu/grid/grid_potential_d0_contract.cu
    src/gpu/grid/grid_potential_deriv_contract.cu
    src/gpu/one_body/one_body.cu
    src/gpu/one_body/one_body_cphf_deriv1.cu
    src/gpu/one_body/one_body_deriv_block.cu
    src/gpu/one_body/one_body_deriv_contract.cu
    src/gpu/overlap_3c/overlap_3c_contraction.cu
    src/gpu/overlap_3c/overlap_3c_gpu.cu
  )
  add_library(libaoint::gpu ALIAS libaoint_gpu)

  target_include_directories(libaoint_gpu
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu
  )
  target_compile_features(libaoint_gpu PUBLIC cxx_std_17)
  set_target_properties(libaoint_gpu PROPERTIES
    OUTPUT_NAME aoint_gpu
    EXPORT_NAME gpu
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR})
  if(WIN32 AND BUILD_SHARED_LIBS)
    target_compile_definitions(libaoint_gpu PRIVATE LIBAOINT_SHARED_CONSUME)
  endif()
  target_compile_options(libaoint_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  if(LIBAOINT_ENABLE_HARDENING)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_definitions(libaoint_gpu PRIVATE _GLIBCXX_ASSERTIONS)
      if(LIBAOINT_USING_LIBCXX)
        target_compile_definitions(libaoint_gpu PRIVATE _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST)
      endif()
      if(LIBAOINT_HAVE_STACK_PROTECTOR)
        target_compile_options(libaoint_gpu PRIVATE
          $<$<COMPILE_LANGUAGE:CXX>:-fstack-protector-strong>
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fstack-protector-strong>)
      endif()
      if(LIBAOINT_HAVE_STACK_CLASH_PROTECTION)
        target_compile_options(libaoint_gpu PRIVATE
          $<$<COMPILE_LANGUAGE:CXX>:-fstack-clash-protection>
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fstack-clash-protection>)
      endif()
      if(LIBAOINT_HAVE_CF_PROTECTION)
        target_compile_options(libaoint_gpu PRIVATE
          $<$<COMPILE_LANGUAGE:CXX>:-fcf-protection=full>
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fcf-protection=full>)
      endif()
      if(LIBAOINT_HAVE_FORTIFY3)
        target_compile_options(libaoint_gpu PRIVATE
          "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>>:-Wp,-U_FORTIFY_SOURCE,-D_FORTIFY_SOURCE=3>"
          "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>>:-Xcompiler=-U_FORTIFY_SOURCE,-D_FORTIFY_SOURCE=3>")
      endif()
      if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        if(LIBAOINT_HAVE_LD_RELRO_NOW)
          target_link_options(libaoint_gpu PRIVATE "LINKER:-z,relro,-z,now")
        endif()
        if(LIBAOINT_HAVE_LD_NOEXECSTACK)
          target_link_options(libaoint_gpu PRIVATE "LINKER:-z,noexecstack")
        endif()
      endif()
    elseif(MSVC)
      if(LIBAOINT_HAVE_MSVC_GS)
        target_compile_options(libaoint_gpu PRIVATE
          $<$<COMPILE_LANGUAGE:CXX>:/GS>
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/GS>)
      endif()
      if(LIBAOINT_HAVE_MSVC_SDL)
        target_compile_options(libaoint_gpu PRIVATE
          $<$<COMPILE_LANGUAGE:CXX>:/sdl>
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/sdl>)
      endif()
      if(LIBAOINT_HAVE_MSVC_GUARD_CF)
        target_compile_options(libaoint_gpu PRIVATE
          $<$<COMPILE_LANGUAGE:CXX>:/guard:cf>
          $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/guard:cf>)
        target_link_options(libaoint_gpu PRIVATE /GUARD:CF)
      endif()
      if(LIBAOINT_HAVE_LD_DYNAMICBASE)
        target_link_options(libaoint_gpu PRIVATE /DYNAMICBASE)
      endif()
      if(LIBAOINT_HAVE_LD_NXCOMPAT)
        target_link_options(libaoint_gpu PRIVATE /NXCOMPAT)
      endif()
      if(LIBAOINT_HAVE_LD_CETCOMPAT)
        target_link_options(libaoint_gpu PRIVATE /CETCOMPAT)
      endif()
    endif()
  endif()
  if(LIBAOINT_ENABLE_WARNINGS)
    if(MSVC)
      target_compile_options(libaoint_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(libaoint_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
    endif()
  endif()
  target_link_libraries(libaoint_gpu
    PUBLIC libaoint
    PRIVATE CUDA::cudart)
  list(APPEND _libaoint_install_targets libaoint_gpu)
endif()

# --------------------------------------------------------------------------
# Install / export
# --------------------------------------------------------------------------
install(TARGETS ${_libaoint_install_targets} EXPORT libaointTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/libaoint.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(LIBAOINT_ENABLE_CUDA)
  install(DIRECTORY include/libaoint DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
else()
  install(DIRECTORY include/libaoint DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    PATTERN "gpu.hpp" EXCLUDE
    PATTERN "gpu" EXCLUDE)
endif()
install(FILES LICENSE NOTICE DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(EXPORT libaointTargets NAMESPACE libaoint::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libaoint)
include(CMakePackageConfigHelpers)
set(_libaoint_cfg_cuda_dep "")
if(LIBAOINT_ENABLE_CUDA)
  set(_libaoint_cfg_cuda_dep "find_dependency(CUDAToolkit)\n")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/libaointConfig.cmake
  "include(CMakeFindDependencyMacro)\n"
  "find_dependency(Threads)\n"
  "${_libaoint_cfg_cuda_dep}"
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

set(_libaoint_pc_private_libs "")
if(CMAKE_THREAD_LIBS_INIT)
  list(APPEND _libaoint_pc_private_libs "${CMAKE_THREAD_LIBS_INIT}")
elseif(CMAKE_USE_PTHREADS_INIT AND NOT APPLE)
  list(APPEND _libaoint_pc_private_libs "-pthread")
endif()
if(NOT MSVC)
  if("c++" IN_LIST CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
    list(APPEND _libaoint_pc_private_libs "-lc++")
    if("c++abi" IN_LIST CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
      list(APPEND _libaoint_pc_private_libs "-lc++abi")
    endif()
  elseif("stdc++" IN_LIST CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
    list(APPEND _libaoint_pc_private_libs "-lstdc++")
  endif()
  list(APPEND _libaoint_pc_private_libs "-lm")
endif()
list(REMOVE_DUPLICATES _libaoint_pc_private_libs)
string(JOIN " " LIBAOINT_PC_LIBS_PRIVATE ${_libaoint_pc_private_libs})

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/libaoint.pc.in
  ${CMAKE_CURRENT_BINARY_DIR}/libaoint.pc
  @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libaoint.pc
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
if(LIBAOINT_ENABLE_CUDA)
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/libaoint_gpu.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/libaoint_gpu.pc
    @ONLY)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libaoint_gpu.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

# --------------------------------------------------------------------------
# Tests, examples, and benchmarks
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
