#!/bin/bash -l
# GPU check on MSI: unit tests on the GPU, then a short Re_tau = 1000 benchmark
# (30 steps on the full 640 x 512 x 640 grid; nothing large is written).
# Submit from the source tree after msi/build.sh:
#   sbatch msi/check_gpu.sbatch
#
# Partition / GPU names below are examples: check what your group can use with
#   sinfo -o "%P %G %l"       (partition, GPUs, time limit)
# and the MSI "Slurm partitions" documentation. Add  #SBATCH -A <group>  if
# you belong to several groups.
#SBATCH --job-name=dns-check
#SBATCH --partition=a100-4
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=00:45:00
#SBATCH --output=dns-check_%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source msi/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== unit tests (GPU) =="
ctest --test-dir "$DNS_BUILD_DIR" --output-on-failure 2>&1 | tail -n 25

echo "== Re_tau = 1000 benchmark: 30 steps =="
OUT="$(mktemp -d "${TMPDIR:-/tmp}/dns-check.XXXXXX")"
"$DNS_BUILD_DIR/dns" inputs/channel_retau1000.in max_steps=30 print_every=10 \
  restart_file= restart_every=0 plane_avg_every=0 plane_avg_prefix= \
  stats_file= summary_file="$OUT/summary.txt"
grep -E "time_per_step|steps" "$OUT/summary.txt"
STEP=$(awk -F' = ' '/^time_per_step/ {print $2}' "$OUT/summary.txt")
if [ -n "$STEP" ]; then
  awk -v s="$STEP" 'BEGIN {
    printf "projected: %.0f ms/step -> t = 30 (111k steps) in %.1f GPU-hours\n", 1e3 * s, 111000 * s / 3600 }'
fi
rm -rf "$OUT"
