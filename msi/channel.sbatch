#!/bin/bash -l
# Production channel run on one MSI GPU, continued automatically across jobs.
#
# Submit from the source tree (after msi/build.sh and msi/check_gpu.sbatch):
#   sbatch msi/channel.sbatch                                   # Re_tau = 1000
#   sbatch --export=ALL,INPUT=inputs/channel_retau180.in msi/channel.sbatch
#   sbatch --export=ALL,RUNDIR=/scratch.global/$USER/retau1000 msi/channel.sbatch
#
# Each job runs dns with wall_time_limit = (Slurm time left) - MARGIN, so it
# stops cleanly, writes the restart file and exits with status 3; the job then
# submits the next one, which continues from the restart. The chain ends when
# the run reaches t_end (exit 0), on an error, or after MAX_JOBS jobs. To stop
# a chain: scancel the running/pending job (the restart file stays usable).
#
# Settings (environment variables, e.g. via sbatch --export=ALL,NAME=value):
#   INPUT     input file, relative to the source tree [inputs/channel_retau1000.in]
#   RUNDIR    where the run lives [<source>/runs/<input name>]: outputs, restarts
#             (~7 GB each, 2-3 kept), a copy of the input (run.in, used by every
#             job of the chain: edit that copy to change a running chain).
#             Large runs: a project or scratch directory (/scratch.global is
#             purged after some weeks: copy results out).
#   EXTRA     extra key=value overrides, space separated (no commas)
#   MAX_JOBS  chain length limit [12]
#   MARGIN    seconds kept for the final restart write [1200]
#
# Partition / GPU names are examples: check `sinfo -o "%P %G %l"` and the MSI
# partition documentation (use a partition with >= 24 h and a 40/80 GB GPU for
# Re_tau = 1000). Add  #SBATCH -A <group>  if you belong to several groups.
#SBATCH --job-name=dns-channel
#SBATCH --partition=a100-4
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out

set -uo pipefail
SRC="${SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
INPUT="${INPUT:-inputs/channel_retau1000.in}"
RUNDIR="${RUNDIR:-$SRC/runs/$(basename "$INPUT" .in)}"
EXTRA="${EXTRA:-}"
MAX_JOBS="${MAX_JOBS:-12}"
MARGIN="${MARGIN:-1200}"
JOB_INDEX="${JOB_INDEX:-1}"

source "$SRC/msi/env.sh"
EXE="$SRC/$DNS_BUILD_DIR/dns"
[ -x "$EXE" ] || { echo "no executable $EXE: run msi/build.sh first" >&2; exit 1; }

mkdir -p "$RUNDIR" && cd "$RUNDIR" || exit 1
[ -f run.in ] || cp "$SRC/$INPUT" run.in

echo "== job $JOB_INDEX/$MAX_JOBS  ($SLURM_JOB_ID on $(hostname))  run dir $RUNDIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Continue from the restart file named in the input, if it exists.
RESTART=$(awk '/^[ \t]*restart_file[ \t]*=/ { sub(/^[^=]*=/, ""); sub(/#.*/, ""); gsub(/[ \t]/, ""); v = $0 } END { print v }' run.in)
ARGS=()
if [ -n "$RESTART" ] && [ -f "$RESTART" ]; then
  ARGS+=("restart_from=$RESTART")
  echo "continuing from $RESTART"
elif [ "$JOB_INDEX" -gt 1 ]; then
  echo "error: job $JOB_INDEX of a chain but no restart file '$RESTART'" >&2
  exit 1
fi

# Seconds left in this job ([days-]hh:mm:ss or mm:ss from squeue), minus MARGIN.
LEFT=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null | awk '
  /^[0-9:-]+$/ { t = $0; d = 0
                 if (index(t, "-")) { split(t, a, "-"); d = a[1]; t = a[2] }
                 n = split(t, b, ":"); s = 0; for (i = 1; i <= n; ++i) s = s * 60 + b[i]
                 print d * 86400 + s }')
WALL=0
if [ -n "$LEFT" ]; then
  WALL=$(( LEFT > 2 * MARGIN ? LEFT - MARGIN : LEFT / 2 ))
  echo "time left ${LEFT} s: wall_time_limit=${WALL}"
else
  echo "warning: could not read the job's time limit; running without wall_time_limit" >&2
fi

# shellcheck disable=SC2086  # EXTRA is a space-separated list of key=value
"$EXE" run.in ${ARGS[@]+"${ARGS[@]}"} wall_time_limit="$WALL" $EXTRA
RC=$?
echo "dns exit status $RC"

if [ "$RC" -eq 3 ]; then
  if [ "$JOB_INDEX" -lt "$MAX_JOBS" ]; then
    NEXT=$(sbatch --parsable \
      --export=ALL,SRC="$SRC",INPUT="$INPUT",RUNDIR="$RUNDIR",MAX_JOBS="$MAX_JOBS",MARGIN="$MARGIN",JOB_INDEX=$((JOB_INDEX + 1)) \
      "$SRC/msi/channel.sbatch")
    echo "submitted job $((JOB_INDEX + 1)): $NEXT"
  else
    echo "MAX_JOBS reached: resubmit by hand to continue (sbatch msi/channel.sbatch with the same RUNDIR)"
  fi
  exit 0
fi
exit "$RC"
