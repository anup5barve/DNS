# DNS solver — project notes

Modular C++17 finite-volume DNS of incompressible flow. Runs on CUDA when
available, otherwise on CPU (OpenMP or serial). Built step by step with tests.

## Design decisions (agreed)
- **Grid**: orthogonal, independently stretched in x, y, z (1-D face-coordinate arrays per direction).
- **Staggered (MAC)**: u,v,w on faces; p and scalars at cell centres.
- **Backend**: kernels written once as `DNS_LAMBDA(int i,int j,int k)` and run via
  `parallel_for` / `parallel_reduce` in `src/core/Backend.hpp`. i is the fastest index.
  No virtual calls inside kernels.
- **CUDA backend** (step 8): flattened 1-D launches (256 threads, 32-bit index; ranges > 2^31 throw);
  `parallel_for` is async, `parallel_reduce` syncs (grid-stride block partials → host, combined in block order:
  reproducible per GPU). Memory: `core/Memory` `Array<T>` = managed memory on CUDA (calloc on CPU), zeroed
  synchronously at allocation; Field data and Axis geometry (ReadMostly) live there, so host code keeps using
  `f(i,j,k)` / `axis.xf()`, which call `fence()` (sync only if kernels are pending). Host code touching an
  `Array` after kernels must `fence()` first. `backendDescription()` names the GPU.
- **Kernel rules** (nvcc extended lambdas): capture by value, never `this`; enclosing function not a private
  member, constructor or `auto`-returning function — gtest `TEST` bodies are private, so tests put kernels in
  free functions or namespace-scope functors; no local types as kernel template args; only DNS_INLINE calls;
  `absval/maxval/minval` (core/Types.hpp) instead of std::abs/std::fmax. Kernel-enclosing helpers sit in named
  namespaces (`bcimpl`, `advimpl`, `rkimpl`, `pcgimpl`), not anonymous ones (MSVC host needs external linkage).
  Compile-checked with nvcc 12.5 (sm_75, double + float, cuFFT linked via CUDA::cufft) in Docker
  `nvidia/cuda:12.5.1-devel-ubuntu22.04`.
- **Scheme selection**: runtime enum → template dispatch (advection schemes, RK2/RK3).
- **Operators** (`src/operators/`): FV divergence/gradient/Laplacian with D(G p) == cell Laplacian;
  conservative advection div(u phi) for any location. Write `out.active()` only, `Assign::Set|Add`
  with a scale; inputs need filled ghosts. Laplacian is 1st order locally at width kinks (stretched
  walls, periodic seams), 2nd order in mean — see `operators/Operators.hpp`.
- **Advection**: Central2, Upwind1, QUICK (WENO5 later); coordinate-based weights for stretched grids;
  `dispatchScheme(enum, generic lambda)` instantiates kernels per scheme.
- **Time** (`src/time/`): Williamson 2N low-storage RK (registers u, q: `q = A q + dt F`, `u += B q`), F only
  added into q (`Assign::Add`). RK2 = Heun/SSP, RK3 = Williamson 3rd order — Wray's γ/ζ RK3 is not 2N-expressible
  with stencil operators (needs a 3rd register); same linear stability. `TimeIntegrator::step(RkSystem&, t, dt)`;
  systems implement `state()`, `addRhs(t, out, scale)` (out += scale F, must not touch state), `endStage`.
  `stableDt`: convective dt·max Σ|u_d|/dx_d ≤ cfl, viscous dt·ν·Σ Gershgorin(lap_d) ≤ viscous; both are
  |dt·eigenvalue|, compare to `realStability`/`imagStability` of the scheme.
- **Fractional step** (`src/solver/FractionalStep`): an `RkSystem`; F = -div(uu) + ν lap u + const body force.
  Each stage: u* = u + B q, lap p = div u*/(B dt), u -= B dt G p, and q -= dt G p (keeps q solenoidal so p is the
  stage pressure / warm start). div u after a stage ≈ rtol·|div u*|. Unset p BCs on walls → Neumann 0.
- **Pressure**: fractional step, projection at every RK substage. Poisson (`src/poisson/`):
  `PoissonSolver` interface + `makePoissonSolver(PoissonType)`: `pcg`, `fft`, `auto` (default in Simulation and
  FlowOptions: fft if `FftSolver::supports(grid)`, else pcg); multigrid later.
  **FftSolver**: direct; real 2-D FFT over two periodic uniform directions (uniform = widths equal to 1e-9
  relative), one tridiagonal (Thomas) per (ka, kb) along the third, any spacing/BC: BC values go to the first/last
  row rhs, homogeneous part into the diagonal; periodic line = cyclic (Sherman-Morrison), n_t = 1, 2 special-cased;
  singular (0,0) line pins its last unknown, compatibility constant subtracted from that mode. Line direction = the
  non-qualifying one, else a 1-cell one, else y. Matches PCG to ≤ 1e-13 on every path; residual ~1e-15 of rhs.
  128×96×128 tanh channel (8-thread CPU): 33 ms/solve vs 1.6 s cold PCG. `src/fft/`: `FftPlan` (host mixed-radix,
  any n) and `RealFft2D` ([batch][nB][nA] layout = cuFFT D2Z/Z2D; cuFFT on CUDA, FftPlan lines + OpenMP on CPU;
  a size-1 direction must be nB). PCG runs on the symmetric `-V*lap`, solves
  for a correction with homogeneous BCs (BC values enter via the initial residual), warm-starts from
  p. Singular (no Dirichlet side): removes a constant from rhs (`stats.compatibility`), returns
  zero volume-mean p. Tolerance: volume-weighted RMS residual vs `rtol*||rhs||`.
- **BCs**: per-field, per-side `BC` (periodic/Dirichlet/Neumann/NoSlip); `fillGhosts()` fills x→y→z over full
  extents (corners = tensor-product); `fillGhosts(layers)` fills only the first layers (PCG uses 1: ~3× faster
  on 2-D grids, where z ghosts outnumber cells). Neumann value is d/dx_d along +x_d, not outward normal. Staggered
  wall faces 0 and n are set by BCs; `Field::active()` is what integrators update.
- **Extra equations**: field registry + generic `ScalarTransport`.
- **I/O**: `key = value` input files (`src/io/Config`: `#` comments, `2*pi`-style numbers, command-line
  `key=value` overrides, `unusedKeys()` warns on typos). `io/VtkWriter`: `.vtr` RectilinearGrid (points = faces,
  CellData: face fields averaged to centres; appended raw binary, real_t precision) + `.pvd` series.
  `scripts/wall_flows.py` has a numpy .vtr reader; VTK's Python reader also opens the files.
- **Runs** (`src/app/Simulation`): built from a Config (keys documented in `Simulation.hpp`); non-periodic
  sides = no-slip walls moving with `FlowCase::wallVelocity`, `FlowCase::bodyForce` drives; initial field sampled
  at faces then projected, p = 0; fixed `dt` or CFL dt, last step lands on `t_end`; `steady_tol` stops on
  max|du/dt| between stats rows; `vtk_prefix`/`vtk_every`; `profiles_file` = `stats/lineProfile` through the
  domain centre (native staggered points + BC wall values). `main.cpp`: `dns [input] [key=value...]`. Examples in `inputs/`.
- **Cases** (`src/cases/FlowCase`): `taylor_green_2d` (any plane, optional `translate_*` background velocity;
  exact), `taylor_green_3d` (no exact solution), `abc` (Beltrami, exact 3-D), `poiseuille` (x periodic, y walls;
  exact start-up cosine series, or `from_rest = false` parabola), `turbulent_channel` (fixed Re_tau = u_tau h/nu,
  forcing u_tau²/h; Reichardt mean + curl-of-potential random waves ∝ (1-η²)², scaled to RMS `perturbation`·u_tau;
  set by a kernel through `FlowCase::initialize()` — host sampling of 10⁸ points is too slow), `cavity` (lid y-hi
  moves with u0; no exact). `FlowCase::isChannel()` adds ub/tau_lo/tau_hi/re_tau to stats rows and the log.
- **Channel statistics** (`stats/PlaneAverages`): x-z plane means per y row, summed over samples (equal weights):
  u, w, p moments (u up to 4th) at native points, uv/uw/vw/vv from centre-interpolated velocities, v, vv at y faces;
  kernels: thread per (i, j) sums along z, then per (j, moment) along x. `write()` → `<prefix>_cells.csv`/`_faces.csv`
  (central moments, wall shear from the 2-point formula exact for a parabola). `channelMonitor()`: bulk + wall shear.
  `scripts/channel_stats.py` folds halves, wall units, optional Lee & Moser comparison.
- **Restarts** (`io/Restart`): binary, whole field blocks (ghosts incl.) + grid face coordinates (checked) + plane-average
  sums; written to `.tmp`, old kept as `.prev`. Fields go through `Field::copyToHost/copyFromHost` (cudaMemcpy: no
  managed-page migration; VtkWriter uses it too). Continuation is bitwise identical (test_channel). Simulation keys
  `restart_from/restart_file/restart_every/wall_time_limit`; `requestStop()` (SIGUSR1/SIGTERM in main) → clean stop;
  `dns` exit 3 = stopped early (resubmit). Restarted runs append to stats_file and resume the .pvd.
- **Memory**: `mem::bytesInUse()` (printed at start-up); Statistics allocates its Laplacian/divergence scratch per call
  (was 4 resident fields). ~66–80 bytes/cell with the FFT solver (+ cuFFT workspace).
- **Statistics** (`src/stats/`): KE, dissipation = -ν<u·lap u> (= ν<|∇u|²> discretely on periodic grids, so
  dKE/dt = -ε with energy-conserving central2), max|u|, RMS div; velocity error norms. Error norms are host loops.
- **Validation** (step 6): `tools/convergence.cpp` → `dns_convergence` (space: translating TG at fixed CFL,
  uniform + stretched; time: same-grid fine-dt RK3 reference; space3d: ABC). `scripts/taylor_green.py` runs
  everything and plots into `output/validation/`. Observed: Central2/QUICK 2, Upwind1 1 (space); RK2 2, RK3 3.
  Inviscid KE drift of RK3 is O(dt³) at fixed time. QUICK is pre-asymptotically ~3 on ABC.
- **Validation** (step 7): `scripts/wall_flows.py` (~20 min). Channel start-up vs exact: order 2 on uniform and
  tanh y (tanh ~4× more accurate during start-up; at steady state the parabola's error is larger on tanh β=2,
  ny=32: 4e-3 vs 1e-3, coarse centre cells). Cavity 128² uniform vs Ghia 1982 (`data/ghia1982_*.csv`):
  max dev ≤ 0.005 (u), ≤ 0.013 (v) for Re 100/400/1000 (Re 1000 run ~10 min); Ghia Table II Re 400 x=0.9063 is a misprint (excluded).
  Explicit viscous dt ∝ dy_min²: tanh walls make steady runs long (channel ny=32 ≈ 260k steps, ~1 min);
  `poisson_rtol = 1e-6` is enough for steady runs (PCG 3–50 its warm-started vs ~200 at 1e-10).
- `real_t` = double (float with `-DDNS_USE_FLOAT=ON`). No MPI for now.
- **MSI (UMN)**: `msi/` — `env.sh` (modules), `build.sh` (explicit `CUDA_ARCH`, default 80: `native` fails on
  GPU-less login nodes), `check_gpu.sbatch` (ctest + 30-step Re_tau 1000 benchmark), `channel.sbatch` (job chain:
  wall_time_limit from `squeue %L` minus MARGIN, resubmits on exit 3, run dir keeps `run.in`). Partition names in the
  sbatch files are unverified examples (`a100-4`). Inputs: `channel_retau180.in` (192×96×160, validation),
  `channel_retau1000.in` (2π×2×π, 640×512×640, tanh β 1.8: dy+ 0.77..7.4, dt 2.7e-4 viscous-limited at
  cfl_viscous 1.8, ~111k steps to t = 30).
- GPU testing is on Google Colab; Colab-specific material lives in `colab/`: `dns_colab.ipynb` (builds CUDA +
  OpenMP, ctest both, runs `compare_backends.py`), `pack_source.sh` (tarball to upload), `compare_backends.py`
  (final-field agreement < 1e-8 on tg2d/tg3d/tg3d_pcg/channel/cavity at poisson_rtol 1e-12; timing reads
  `time_per_step` from the summary file: Simulation times its own step loop with fence(), first step excluded —
  differencing whole-process wall times failed on the GPU, where CUDA start-up jitter ≫ step time).
  OpenMP vs serial agree to ≤ 3e-14. Colab T4 (2026-12-17/18): all tests pass, CPU vs GPU fields agree to ≤ 3e-14;
  GPU ms/step (speed-up vs Colab's 2-vCPU OpenMP): TG3D 64³ 9.7 (26×), 128³ 68 (31×); TG2D 512² 13 (38×);
  tanh channel 128×96×128 74 (23×), 192×144×192 249 (25×) ≈ 47 ns/cell/step (T4 FP64 is 1/32 rate).

## Build & test
```
cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
```
Options: `DNS_ENABLE_CUDA`, `DNS_ENABLE_OPENMP`, `DNS_USE_FLOAT`, `DNS_BUILD_TESTS`.
New .cpp files must be passed to `dns_cuda_sources()` so nvcc compiles them in CUDA builds.
On macOS, OpenMP needs `brew install libomp` (picked up automatically).
OpenMP regions only fork for ranges ≥ `kOmpMinWork` (16384) points (`core/Backend.hpp`); small 2-D grids
were ~8× slower threaded. Jacobi-PCG iterations grow ∝ n, so 2-D studies cost ~n⁴ (keep max_n ≤ 128 until multigrid).

## Roadmap
0 skeleton/backend ✅ · 1 stretched grid ✅ · 2 fields + BCs ✅ · 3 operators/advection ✅ ·
4 Poisson (PCG) ✅ · FFT Poisson ✅ (step 10 item, done early for the channel) · 5 RK2/RK3 + fractional step ✅ · 6 Config/main/stats + Taylor-Green validation ✅ ·
7 VTK + channel/cavity ✅ · 8 CUDA backend + Colab ✅ (T4 verified) · turbulent channel + restarts + MSI scripts ✅
(not yet run on MSI) · 9 scalar transport · 10 multigrid + profiling (FFT done) · later: MPI/multi-GPU (cuDecomp),
implicit wall-normal diffusion (removes the viscous dt limit), coarse→fine restart interpolation

## Conventions
- Tests print pass/fail and error norms only (keep output short).
- Validate order of accuracy on uniform AND stretched grids. Shared MMS/grid-family helpers in
  `tests/Mms.hpp` (BC-consistent parity so ghosts are exact; check max and mean norms).
