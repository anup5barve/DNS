# DNS

A modular C++17 finite-volume solver for direct numerical simulation (DNS) of incompressible flow on
stretched orthogonal grids. One source tree runs on NVIDIA GPUs (CUDA) or on CPUs (OpenMP or serial).

## Features

- **Grid**: orthogonal, independently stretched in x, y and z (uniform, tanh, ...); staggered (MAC) layout with
  velocities on faces and pressure/scalars at cell centres.
- **Spatial discretisation**: conservative finite-volume operators, discretely consistent so that
  div(grad p) equals the cell Laplacian. Advection is Central2 (energy-conserving), Upwind1 or QUICK, with
  coordinate-based weights on stretched grids.
- **Time integration**: low-storage (2N) Runge-Kutta, RK2 (Heun/SSP) or RK3 (Williamson). Fixed dt or CFL-based
  dt with convective and viscous limits.
- **Pressure**: fractional-step projection at every RK substage. Two Poisson solvers:
  - a direct FFT solver: 2-D real FFT over two periodic uniform directions plus a tridiagonal solve along the
    third, any spacing;
  - Jacobi-preconditioned conjugate gradient (PCG) for any grid/BC combination.

  `poisson = auto` picks FFT when the grid allows it.
- **Boundary conditions**: periodic, Dirichlet, Neumann and no-slip, set per field and per side. Walls can move.
- **Backends**: kernels are written once as `DNS_LAMBDA(i, j, k)` and run through `parallel_for` /
  `parallel_reduce`, which map to CUDA (managed memory, cuFFT) or OpenMP. The CPU and GPU results agree to
  about 1e-14.
- **Cases**: 2-D/3-D Taylor-Green, ABC (Beltrami) flow, laminar Poiseuille start-up, turbulent channel at a fixed
  Re_tau, lid-driven cavity.
- **I/O and statistics**: `key = value` input files with command-line overrides; VTK `.vtr`/`.pvd` output for
  ParaView; CSV time histories; channel plane/time averages (mean, Reynolds stresses, higher moments, wall shear);
  binary restarts for multi-job runs. A restarted run continues bitwise identically.

## Build and test

Requirements: CMake ≥ 3.20 (GoogleTest is fetched automatically) and a C++17 compiler. OpenMP is optional (on macOS: `brew install libomp`). The CUDA
toolkit is optional (tested with nvcc 12.5). Python 3 with numpy and matplotlib is needed for the validation scripts.

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| CMake option        | Default | Meaning                                       |
|---------------------|---------|-----------------------------------------------|
| `DNS_ENABLE_CUDA`   | ON      | Use the CUDA backend if `nvcc` is found        |
| `DNS_ENABLE_OPENMP` | ON      | OpenMP for the CPU backend                     |
| `DNS_USE_FLOAT`     | OFF     | Single precision (default is double)           |
| `DNS_BUILD_TESTS`   | ON      | Build the unit tests                           |

## Running

```bash
./build/dns inputs/taylor_green_2d.in                                 # run a case
./build/dns inputs/taylor_green_2d.in advection=quick nx=128 ny=128   # key=value overrides
./build/dns inputs/channel.in                  # Poiseuille, tanh-stretched walls, to steady state
./build/dns inputs/cavity.in nu=0.001          # lid-driven cavity, Re = 1000
```

Input files are `key = value` (see `inputs/` and `src/app/Simulation.hpp` for all keys). Each run prints kinetic
energy (compared with the exact value when one is known), dissipation, divergence and Poisson iterations.
Output keys:

- `stats_file`: a CSV time history;
- `vtk_prefix` / `vtk_every`: VTK snapshots;
- `profiles_file`: centreline profiles;
- `steady_tol`: stop once the flow is steady.

### Turbulent channel

Constant pressure gradient at a fixed Re_tau, with plane- and time-averaged statistics and restart files:

```bash
./build/dns inputs/channel_retau180.in         # validation case (Re_tau = 180)
python3 scripts/channel_stats.py output/retau180/avg --stats output/retau180/stats.csv
```

For Re_tau = 1000 on a GPU cluster (UMN MSI: build, Slurm job chain with automatic resubmission), see
[msi/README.md](msi/README.md).

### GPU

If `nvcc` is on the path, the build uses the CUDA backend, and `dns` prints the device it runs on. To test on
Google Colab and compare CPU and GPU results and timings, see [colab/README.md](colab/README.md).

## Validation

```bash
python3 scripts/taylor_green.py   # Taylor-Green / ABC decay + convergence  -> output/validation/
python3 scripts/wall_flows.py     # channel start-up vs exact, cavity vs Ghia et al. (1982)
```

Observed results:

- **Spatial order** (uniform and stretched grids): 2 for Central2 and QUICK, 1 for Upwind1.
- **Temporal order**: 2 for RK2, 3 for RK3.
- **Laminar channel start-up**: second order against the exact series solution.
- **Lid-driven cavity**, 128², against Ghia et al. (1982) at Re = 100, 400 and 1000: largest deviation ≤ 0.005 in u
  and ≤ 0.013 in v.
- **CPU vs GPU**: final fields agree to ≤ 3e-14 on a Colab T4. The GPU is 23–38× faster than Colab's 2-vCPU
  OpenMP run.

## Layout

```
src/core        backend (parallel_for/reduce, CUDA/OpenMP/serial), memory, types
src/mesh        stretched grids
src/fields      staggered fields, field registry
src/bc          boundary conditions and ghost filling
src/operators   divergence, gradient, Laplacian, advection schemes
src/time        low-storage RK integrators, stable dt
src/poisson     PCG and FFT Poisson solvers
src/fft         mixed-radix FFT, 2-D real FFT (cuFFT on GPU)
src/solver      fractional-step Navier-Stokes system
src/cases       flow cases (initial conditions, forcing, exact solutions)
src/stats       global statistics, channel plane averages
src/io          config parser, VTK writer, restarts
src/app         Simulation driver;  src/main.cpp -> dns executable
tests/          unit and convergence tests (ctest)
tools/          dns_convergence (order-of-accuracy studies)
scripts/        validation and post-processing (Python)
inputs/         example input files
data/           reference data (Ghia et al. 1982)
colab/, msi/    GPU testing on Colab, UMN MSI cluster scripts
```

## Roadmap

Done: stretched grids, staggered operators, PCG and FFT Poisson solvers, RK2/RK3 fractional step, validation
suite, VTK output, CUDA backend, turbulent channel with restarts.

Next:

- passive scalar transport;
- multigrid Poisson solver and profiling;
- MPI/multi-GPU;
- implicit wall-normal diffusion;
- coarse-to-fine restart interpolation.
