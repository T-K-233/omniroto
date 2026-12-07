# roto's C++ core: the extension module roto._core (nanobind), linked with BLASFEO, patched HPIPM and libmujoco.
# scikit-build-core runs this file when pip or uv builds the package (pyproject.toml).
cmake_minimum_required(VERSION 3.26)
project(roto_core LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The nanobind library compiles with these flags; nanobind_add_module adds -Os to the sources of cpp/, which wins there
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")

find_package(Python 3.14 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

# MuJoCo: the headers and libmujoco of the mujoco-core wheel of the build environment, found without importing it
execute_process(COMMAND "${Python_EXECUTABLE}" -c
                "import importlib.util; print(importlib.util.find_spec('mujoco').submodule_search_locations[0])"
                OUTPUT_VARIABLE MUJOCO_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(MUJOCO_LIB ${MUJOCO_DIR}/libmujoco.so.4.0.1)
if(NOT EXISTS ${MUJOCO_LIB})
  message(FATAL_ERROR "roto: ${MUJOCO_LIB} not found (mujoco-core 4.0.1 in the build environment)")
endif()

# BLASFEO 0.1.4.3 (TARGET=X64_INTEL_HASWELL, LA=HIGH_PERFORMANCE) and HPIPM 0.1.4 (TARGET=AVX) with
# cpp/patches/hpipm-structured-rows.patch, from the GitHub release tarballs (checked by SHA-256), built with their
# Makefiles as static libraries (-O2 -fPIC). ROTO_TARBALLS=DIR (environment, an absolute path) takes the two
# tarballs from DIR.
if(DEFINED ENV{ROTO_TARBALLS})
  set(BLASFEO_URL $ENV{ROTO_TARBALLS}/blasfeo-0.1.4.3.tar.gz)
  set(HPIPM_URL $ENV{ROTO_TARBALLS}/hpipm-0.1.4.tar.gz)
else()
  set(BLASFEO_URL https://github.com/giaf/blasfeo/archive/refs/tags/0.1.4.3.tar.gz)
  set(HPIPM_URL https://github.com/giaf/hpipm/archive/refs/tags/0.1.4.tar.gz)
endif()
set(DEPS ${CMAKE_CURRENT_BINARY_DIR}/deps)
include(ExternalProject)
ExternalProject_Add(blasfeo_build
  URL ${BLASFEO_URL}
  URL_HASH SHA256=92e33e00be7d2a814ecc982b23bfb86a50b71a168abb9009766801fb957e9046
  SOURCE_DIR ${DEPS}/blasfeo
  BUILD_IN_SOURCE ON
  CONFIGURE_COMMAND ""
  # BLASFEO's Makefile reads CC and CFLAGS from the environment: unset, so its own flags apply
  BUILD_COMMAND ${CMAKE_COMMAND} -E env --unset=CC --unset=CFLAGS
                make -j8 static_library TARGET=X64_INTEL_HASWELL LA=HIGH_PERFORMANCE
  INSTALL_COMMAND ""
  BUILD_BYPRODUCTS ${DEPS}/blasfeo/lib/libblasfeo.a)
ExternalProject_Add(hpipm_build
  URL ${HPIPM_URL}
  URL_HASH SHA256=1af1041fb6610f5bfcde3e8d8c02731dc52a937e589d65db73e28dcfa8c4cef3
  SOURCE_DIR ${DEPS}/hpipm
  BUILD_IN_SOURCE ON
  PATCH_COMMAND patch -p1 --quiet -i ${CMAKE_CURRENT_SOURCE_DIR}/cpp/patches/hpipm-structured-rows.patch
  CONFIGURE_COMMAND ""
  BUILD_COMMAND make -j8 static_library TARGET=AVX BLASFEO_PATH=${DEPS}/blasfeo
  INSTALL_COMMAND ""
  DEPENDS blasfeo_build
  BUILD_BYPRODUCTS ${DEPS}/hpipm/lib/libhpipm.a)

nanobind_add_module(_core NB_STATIC
  cpp/module.cpp cpp/pairs.cpp cpp/frame.cpp cpp/ocp.cpp cpp/pieces.cpp cpp/bvh.cpp)
add_dependencies(_core hpipm_build)
target_include_directories(_core PRIVATE ${DEPS}/hpipm/include ${DEPS}/blasfeo/include ${MUJOCO_DIR}/include)
# hpipm before blasfeo (static link order); --exclude-libs keeps their symbols out of the module's dynamic table
target_link_libraries(_core PRIVATE ${DEPS}/hpipm/lib/libhpipm.a ${DEPS}/blasfeo/lib/libblasfeo.a ${MUJOCO_LIB} m)
target_link_options(_core PRIVATE -Wl,--exclude-libs,ALL)
# No FMA contraction: each function spells its floating-point operations in numpy's order (fp.hpp). AVX2 and FMA as in
# BLASFEO's Haswell target.
target_compile_options(_core PRIVATE -mavx2 -mfma -ffp-contract=off -Wall)
# libmujoco of the mujoco package next to roto in site-packages
set_target_properties(_core PROPERTIES INSTALL_RPATH "$ORIGIN/../mujoco" BUILD_WITH_INSTALL_RPATH ON)
install(TARGETS _core LIBRARY DESTINATION roto)
