# Running on MSI (University of Minnesota) GPUs

Turbulent channel at Re_tau = 1000 on one GPU: 640 x 512 x 640 cells in a 2π x 2 x π box
(`inputs/channel_retau1000.in`). This uses about 15 GiB plus cuFFT workspace, so it fits a 40 GB or
80 GB A100. The code has no MPI: one run uses one GPU.

## 1. Build (login node)

```bash
git clone <your repo> dns && cd dns         # or copy the source tree
bash msi/build.sh                           # CUDA build for A100 (sm_80) -> build-msi/dns
```

`msi/env.sh` loads the `cuda`, `gcc` and `cmake` modules. Module names change over time, so check them with
`module avail cuda` and pin the versions if needed, e.g. `DNS_CUDA_MODULE=cuda/12.4 bash msi/build.sh`. You need
CUDA 11.8 or newer (12.x recommended) and CMake 3.20 or newer. If no recent cmake module exists, `pip install --user cmake` works.
Building does not need a GPU. The GPU architecture is set explicitly (`CUDA_ARCH`, default 80): sm_80 code
also runs on A40, L40S and H100. Use `CUDA_ARCH=90` for native H100 code, or `70` for a V100.
The unit tests download GoogleTest at configure time. Use `TESTS=OFF` if there is no internet access.

## 2. Check on a GPU node (~10 min)

Before submitting, edit the partition and GPU lines in the `.sbatch` files. Use what your group has access to:
`sinfo -o "%P %G %l"` and the MSI "Slurm partitions" page list the options. The files use
`--partition=a100-4 --gres=gpu:a100:1` as an example.

```bash
sbatch msi/check_gpu.sbatch       # GPU unit tests + 30 steps of the full Re_tau = 1000 grid
cat dns-check_<jobid>.out         # all tests passed?  "projected: ... GPU-hours"
```

The benchmark prints the measured ms/step and the cost of the full run (about 111k steps to t = 30 h/u_tau).

## 3. Validate at Re_tau = 180 (recommended, < 1 h)

```bash
sbatch --export=ALL,INPUT=inputs/channel_retau180.in msi/channel.sbatch
python3 scripts/channel_stats.py runs/channel_retau180/output/retau180/avg \
    --stats runs/channel_retau180/output/retau180/stats.csv \
    --lm-mean LM_Channel_0180_mean_prof.dat --lm-fluc LM_Channel_0180_vel_fluc_prof.dat
```

Download the Lee & Moser profile files from https://turbulence.oden.utexas.edu. Expect U+ within a few
tenths and the u_rms+ peak (about 2.7 at y+ ≈ 15) within a few percent. Second-order schemes on this grid are
slightly less accurate than spectral ones.

## 4. Production: Re_tau = 1000

```bash
sbatch msi/channel.sbatch                                         # runs/channel_retau1000/
sbatch --export=ALL,RUNDIR=/path/with/space/retau1000 msi/channel.sbatch
```

- Each job runs until about 20 min before its time limit (`wall_time_limit`). It then writes
  `output/retau1000/restart.rst` (about 7 GB; the previous one is kept as `.prev`), exits with status 3 and submits the next
  job, which continues from the restart. The chain ends at `t_end` (or after `MAX_JOBS` jobs, default 12).
- To monitor progress, run `tail -f runs/channel_retau1000/output/retau1000/stats.csv`. The `re_tau` column is the instantaneous
  wall shear and should settle around 1000. Plane averages start at `plane_avg_start = 10`. If the transient is
  not over by then, edit `runs/channel_retau1000/run.in`: raise `plane_avg_start` and `t_end`. The next job
  applies the change and discards the averages collected before the new start.
- Results: `output/retau1000/avg_cells.csv` / `avg_faces.csv` are updated with every restart. Then run
  `scripts/channel_stats.py` as in step 3, with the `LM_Channel_1000_*` files.
- Disk use: restarts take 14–21 GB while writing, and each 3-D VTK snapshot takes about 6.7 GB (off by default). Home quotas may be
  too small, so use a project or scratch directory for `RUNDIR`. `/scratch.global` is purged, so copy results
  out of it.
- To stop a chain: `scancel <jobid>`. The last restart file stays valid. Submit `channel.sbatch` again with the same
  `RUNDIR` to continue.

## Notes

- `dns` exits with status 0 when the run is done, 1 on an error and 3 when it stopped early, with the restart written. A
  `SIGUSR1` or `SIGTERM` also makes it stop after the current step and write its restart.
- Host memory: `--mem=60G` covers the host-side buffers used when writing restarts.
- Time step: the viscous limit of the wall cells (Δy+ = 0.77) sets dt ≈ 2.7e-4 h/u_tau. The convective
  limit at CFL 1 is close (about 3e-4).
