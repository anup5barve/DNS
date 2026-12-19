#!/bin/bash
# Builds the CUDA version on MSI. Run from the source tree, on a login node
# (compiling needs nvcc, not a GPU):
#
#   bash msi/build.sh                       # A100 (sm_80; also runs on A40/L40S/H100)
#   CUDA_ARCH="80;90" bash msi/build.sh     # add native H100 code
#   CUDA_ARCH=70 bash msi/build.sh          # V100
#   TESTS=OFF bash msi/build.sh             # skip the unit tests (no GoogleTest download)
#
# Output: $DNS_BUILD_DIR/dns (default build-msi/dns). Then test on a GPU node:
#   sbatch msi/check_gpu.sbatch
set -euo pipefail
cd "$(dirname "$0")/.."
source msi/env.sh

ARCH="${CUDA_ARCH:-80}"
TESTS="${TESTS:-ON}"
JOBS="${JOBS:-8}"

command -v nvcc >/dev/null || { echo "nvcc not found: load a CUDA module (msi/env.sh)" >&2; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found: load a cmake module (msi/env.sh)" >&2; exit 1; }
echo "nvcc : $(nvcc --version | tail -n 2 | head -n 1)"
echo "gcc  : $(gcc --version | head -n 1)"
echo "cmake: $(cmake --version | head -n 1)"

mkdir -p "$DNS_BUILD_DIR"
LOG="$DNS_BUILD_DIR/configure.log"
cmake -S . -B "$DNS_BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DDNS_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DDNS_BUILD_TESTS="$TESTS" | tee "$LOG"
if ! grep -q "DNS backend   : CUDA" "$LOG"; then
  echo "error: CMake did not select the CUDA backend (see $LOG)" >&2
  exit 1
fi
cmake --build "$DNS_BUILD_DIR" -j "$JOBS"
echo "built $DNS_BUILD_DIR/dns (CUDA, sm_$ARCH)"
