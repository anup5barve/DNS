cmake_minimum_required(VERSION 3.20)
project(DNS VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(DNS_ENABLE_CUDA   "Use the CUDA backend if a CUDA compiler is found" ON)
option(DNS_ENABLE_OPENMP "Use OpenMP for the CPU backend if available"     ON)
option(DNS_USE_FLOAT     "Single precision (default: double)"              OFF)
option(DNS_BUILD_TESTS   "Build unit tests"                                ON)

# -----------------------------------------------------------------------------
# Backend selection: CUDA > OpenMP > Serial
# -----------------------------------------------------------------------------
set(DNS_BACKEND Serial)

if(DNS_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
      else()
        set(CMAKE_CUDA_ARCHITECTURES 75) # Colab T4; override with -DCMAKE_CUDA_ARCHITECTURES=...
        # (MSI: 80 = A100, 86 = A40, 90 = H100, 70 = V100; native needs a GPU at configure time)
      endif()
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(DNS_BACKEND CUDA)
  endif()
endif()

if(DNS_BACKEND STREQUAL "Serial" AND DNS_ENABLE_OPENMP)
  # Apple clang has no bundled OpenMP runtime; pick up Homebrew's libomp.
  if(APPLE AND NOT DEFINED OpenMP_ROOT)
    foreach(p /opt/homebrew/opt/libomp /usr/local/opt/libomp)
      if(EXISTS ${p})
        set(OpenMP_ROOT ${p})
        break()
      endif()
    endforeach()
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    set(DNS_BACKEND OpenMP)
  endif()
endif()

string(TOUPPER ${DNS_BACKEND} DNS_BACKEND_UPPER)

# Compile the given sources with nvcc when the CUDA backend is active, so the
# same .cpp files serve every backend.
function(dns_cuda_sources)
  if(DNS_BACKEND STREQUAL "CUDA")
    set_source_files_properties(${ARGN} PROPERTIES LANGUAGE CUDA)
  endif()
endfunction()

# -----------------------------------------------------------------------------
# Core library
# -----------------------------------------------------------------------------
set(DNS_CORE_SOURCES
  src/core/Backend.cpp
  src/core/Memory.cpp
  src/mesh/Stretching.cpp
  src/mesh/Grid.cpp
  src/fields/Field.cpp
  src/fields/FieldRegistry.cpp
  src/bc/BC.cpp
  src/bc/BoundaryConditions.cpp
  src/operators/Operators.cpp
  src/operators/advection/Advection.cpp
  src/poisson/PoissonSolver.cpp
  src/poisson/PcgSolver.cpp
  src/poisson/FftSolver.cpp
  src/fft/FftPlan.cpp
  src/fft/RealFft2D.cpp
  src/time/TimeIntegrator.cpp
  src/time/StableDt.cpp
  src/solver/FractionalStep.cpp
  src/io/Config.cpp
  src/io/VtkWriter.cpp
  src/io/Restart.cpp
  src/cases/FlowCase.cpp
  src/stats/Statistics.cpp
  src/stats/PlaneAverages.cpp
  src/app/Simulation.cpp)
add_library(dns_core STATIC ${DNS_CORE_SOURCES})
dns_cuda_sources(${DNS_CORE_SOURCES})
target_include_directories(dns_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(dns_core PUBLIC
  DNS_BACKEND_${DNS_BACKEND_UPPER}
  DNS_VERSION="${PROJECT_VERSION}"
  $<$<BOOL:${DNS_USE_FLOAT}>:DNS_USE_FLOAT>)
target_compile_options(dns_core PUBLIC
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr>)
if(DNS_BACKEND STREQUAL "OpenMP")
  target_link_libraries(dns_core PUBLIC OpenMP::OpenMP_CXX)
endif()
# std::filesystem lives in a separate library before GCC 9 (e.g. RHEL/Rocky 8 system gcc).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  target_link_libraries(dns_core PUBLIC stdc++fs)
endif()
if(DNS_BACKEND STREQUAL "CUDA")
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(dns_core PUBLIC CUDA::cufft)
endif()

add_executable(dns src/main.cpp)
dns_cuda_sources(src/main.cpp)
target_link_libraries(dns PRIVATE dns_core)

# Order-of-accuracy studies (Taylor-Green, ABC); see tools/convergence.cpp.
add_executable(dns_convergence tools/convergence.cpp)
dns_cuda_sources(tools/convergence.cpp)
target_link_libraries(dns_convergence PRIVATE dns_core)

if(DNS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(DNS_USE_FLOAT)
  set(_dns_precision float)
else()
  set(_dns_precision double)
endif()
message(STATUS "DNS backend   : ${DNS_BACKEND}")
message(STATUS "DNS precision : ${_dns_precision}")
message(STATUS "DNS build type: ${CMAKE_BUILD_TYPE}")
