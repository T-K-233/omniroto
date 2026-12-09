# roto's C++ core: the extension module roto._core (nanobind), built on Eigen and OpenMP and linked with libmujoco.
# scikit-build-core runs this file when pip or uv builds the package (pyproject.toml).
cmake_minimum_required(VERSION 3.26)
project(roto_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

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

# Eigen 3.4.0, headers only, from the release tarball (checked by SHA-256). ROTO_TARBALLS=DIR (environment, an absolute
# path) takes the tarball from DIR.
if(DEFINED ENV{ROTO_TARBALLS})
  set(EIGEN_URL $ENV{ROTO_TARBALLS}/eigen-3.4.0.tar.gz)
else()
  set(EIGEN_URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz)
endif()
include(FetchContent)
FetchContent_Declare(eigen
  URL ${EIGEN_URL}
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR no-cmake)   # the headers alone: Eigen's own CMake project is not configured
FetchContent_MakeAvailable(eigen)
find_package(OpenMP REQUIRED COMPONENTS CXX)

nanobind_add_module(_core NB_STATIC NOMINSIZE cpp/module.cpp cpp/engine.cpp cpp/bvh.cpp)
target_include_directories(_core SYSTEM PRIVATE ${eigen_SOURCE_DIR} ${MUJOCO_DIR}/include)
target_link_libraries(_core PRIVATE ${MUJOCO_LIB} OpenMP::OpenMP_CXX m)
# Eigen's own threads are off: the loops over the frames are the parallel ones (cpp/engine.cpp, cpp/qp.hpp).
target_compile_definitions(_core PRIVATE EIGEN_DONT_PARALLELIZE EIGEN_MPL2_ONLY)
# AVX2 and FMA for Eigen's kernels. The kernels that follow numpy's operation order (fp.hpp) build without FMA
# contraction, so a * b + c rounds twice there and an fma is spelled std::fma.
target_compile_options(_core PRIVATE -mavx2 -mfma -Wall)
set_source_files_properties(cpp/module.cpp cpp/bvh.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# libmujoco of the mujoco package next to roto in site-packages
set_target_properties(_core PROPERTIES INSTALL_RPATH "$ORIGIN/../mujoco" BUILD_WITH_INSTALL_RPATH ON)
install(TARGETS _core LIBRARY DESTINATION roto)
