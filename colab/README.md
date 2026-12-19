# Colab: CUDA build, tests and CPU vs GPU comparison

`dns_colab.ipynb` builds the solver with CUDA and with OpenMP on a Colab GPU runtime, runs `ctest`
on both, and runs `compare_backends.py` (field-by-field agreement + time per step).

1. On your machine: `sh colab/pack_source.sh` → `output/colab/dns_src.tar.gz`
   (or push the repo somewhere and use `SOURCE = "git"` in the notebook).
2. Open `colab/dns_colab.ipynb` in Colab (*File → Upload notebook*), select a GPU runtime
   (*Runtime → Change runtime type → T4 GPU*), *Run all*, upload the tarball when asked.
3. Results: `output/backends/agreement.csv`, `timing.csv`, `timing.png` (downloadable from the last cell).

Pressure: `poisson = auto` uses the FFT solver (cuFFT on the GPU) when two directions are periodic and
uniform (Taylor-Green, channel), else PCG (cavity).

Expected: all tests pass on both builds; agreement ≤ 1e-8 relative on every field (round-off: the GPU
sums reductions in another order and contracts to FMA); the GPU wins on large 3-D grids and loses on
small 2-D ones, where each kernel is a few microseconds of work and launch latency dominates.

`compare_backends.py` runs anywhere with two builds, e.g. OpenMP vs serial on a laptop:
`python3 colab/compare_backends.py --cpu build --gpu build-serial --quick`.

Notes
- `CMAKE_CUDA_ARCHITECTURES` defaults to `native` (CMake ≥ 3.24), else 75 (T4).
- Data lives in CUDA managed memory; Colab's Linux drivers allow concurrent host/device access.
  Kernel errors surface at the next sync point; rerun with `CUDA_LAUNCH_BLOCKING=1` to locate one.
- Local compile check without a GPU (Docker, arm64 or x86-64):
  `docker run --rm -v "$PWD":/repo:ro nvidia/cuda:12.5.1-devel-ubuntu22.04 ...` with `cmake` ≥ 3.24 and
  `ca-certificates` installed (googletest is fetched over HTTPS); the build compiles and lists tests, running them
  needs a GPU.
