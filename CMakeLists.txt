cmake_minimum_required(VERSION 3.19...3.26)
project(gpulite_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(GPULITE_PORTABLE "Disable -march=native for distributable wheels" OFF)
option(GPULITE_STABLE_ABI "Build Python 3.12+ stable ABI module" OFF)
if(DEFINED ENV{CIBUILDWHEEL})
  set(GPULITE_PORTABLE ON)
endif()

if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  find_package(Python 3.8 QUIET COMPONENTS Interpreter Development.Module)
  if(NOT TARGET Python::Module)
    if(NOT Python_INCLUDE_DIR AND PYTHON_INCLUDE_DIRS)
      set(Python_INCLUDE_DIR "${PYTHON_INCLUDE_DIRS}")
    elseif(NOT Python_INCLUDE_DIR AND DEFINED ENV{PREFIX})
      file(GLOB _gpulite_py_incs "$ENV{PREFIX}/include/python3.*")
      if(_gpulite_py_incs)
        list(GET _gpulite_py_incs 0 Python_INCLUDE_DIR)
      endif()
    endif()
    add_library(Python::Module INTERFACE IMPORTED)
    if(Python_INCLUDE_DIR)
      set_target_properties(Python::Module PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${Python_INCLUDE_DIR}")
    endif()
  endif()
  if(NOT TARGET Python::Interpreter)
    add_executable(Python::Interpreter IMPORTED)
    if(Python_EXECUTABLE)
      set_target_properties(Python::Interpreter PROPERTIES
        IMPORTED_LOCATION "${Python_EXECUTABLE}")
    endif()
  endif()
  if(NOT Python_VERSION OR Python_VERSION VERSION_LESS "3.10")
    if(PYTHON_VERSION AND NOT PYTHON_VERSION VERSION_LESS "3.10")
      set(Python_VERSION "${PYTHON_VERSION}")
    else()
      set(Python_VERSION "3.13")
    endif()
  endif()
  if(NOT DEFINED Python_SOABI AND NOT DEFINED SKBUILD_SOABI)
    set(Python_SOABI "cpython-313-wasm32-emscripten")
  endif()
  if(NOT DEFINED Python_SOSABI AND NOT DEFINED SKBUILD_SOSABI)
    set(Python_SOSABI "abi3")
  endif()
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(
    _gpulite_cpp
    NB_STATIC NOMINSIZE
    src/nb_module.cpp
  )
  target_compile_options(_gpulite_cpp PRIVATE
    -O3 -funroll-loops -ffp-contract=off -msimd128 -fPIC -fexceptions -Wno-unknown-pragmas
  )
  target_link_options(_gpulite_cpp PRIVATE
    -fexceptions -sWASM=1 -sSIDE_MODULE=2 -sWASM_BIGINT
  )
  if(TARGET nanobind-static)
    target_compile_options(nanobind-static PRIVATE -fexceptions)
  endif()
else()
  set(_py_components Interpreter Development.Module)
  if(GPULITE_STABLE_ABI)
    list(APPEND _py_components Development.SABIModule)
  endif()
  find_package(Python 3.11 REQUIRED COMPONENTS ${_py_components})
  find_package(nanobind CONFIG REQUIRED)

  set(_nb_flags NB_STATIC NOMINSIZE)
  if(GPULITE_STABLE_ABI)
    list(APPEND _nb_flags STABLE_ABI)
  endif()

  set(_gpulite_sources src/nb_module.cpp)
  if(APPLE)
    enable_language(OBJCXX)
    list(APPEND _gpulite_sources src/metal_runner.mm)
    set_source_files_properties(src/metal_runner.mm PROPERTIES
      COMPILE_OPTIONS "-fobjc-arc"
    )
  endif()

  nanobind_add_module(
    _gpulite_cpp
    ${_nb_flags}
    ${_gpulite_sources}
  )
  if(MSVC)
    target_compile_options(_gpulite_cpp PRIVATE /O2 /fp:precise /wd4068)
  else()
    target_compile_options(_gpulite_cpp PRIVATE
      -O3 -funroll-loops -ffp-contract=off -Wno-unknown-pragmas
    )
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-fopenmp-simd" _have_omp_simd)
    if(_have_omp_simd)
      target_compile_options(_gpulite_cpp PRIVATE -fopenmp-simd)
    endif()
    if(NOT CMAKE_CROSSCOMPILING AND NOT GPULITE_PORTABLE)
      target_compile_options(_gpulite_cpp PRIVATE -march=native)
    endif()
  endif()
  if(APPLE)
    target_link_libraries(_gpulite_cpp PRIVATE
      "-framework Metal"
      "-framework Foundation"
    )
  elseif(UNIX)
    target_link_libraries(_gpulite_cpp PRIVATE ${CMAKE_DL_LIBS})
  endif()
endif()

install(TARGETS _gpulite_cpp LIBRARY DESTINATION gpulite)
