# Environment for building and running on MSI (University of Minnesota).
# Sourced by msi/build.sh and the sbatch scripts.
#
# Module names and default versions change over time: check with
#   module avail cuda      module avail gcc      module avail cmake
# and pin versions here (or export DNS_CUDA_MODULE=cuda/12.x before sourcing).
# Requirements: CUDA >= 11.8 (12.x recommended), a host gcc that this CUDA
# supports (CUDA 12.x: gcc 8..12/13), CMake >= 3.20.

_dns_load() {
  if ! module load "$1" 2>/dev/null; then
    echo "msi/env.sh: warning: 'module load $1' failed (check 'module avail ${1%%/*}')" >&2
  fi
}

if command -v module >/dev/null 2>&1; then
  _dns_load "${DNS_CUDA_MODULE:-cuda}"
  _dns_load "${DNS_GCC_MODULE:-gcc}"
  _dns_load "${DNS_CMAKE_MODULE:-cmake}"
fi
unset -f _dns_load

# Build directory used by all msi/ scripts (relative to the source tree).
export DNS_BUILD_DIR="${DNS_BUILD_DIR:-build-msi}"
