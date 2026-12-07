#!/bin/bash
#SBATCH -J pfvmc2d
#SBATCH -p i8cpu
#SBATCH -N 8
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH -t 00:30:00
#SBATCH --exclusive

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

# ============================================================
# Environment
# ============================================================

module purge
module load gcc/10.1.0 openmpi/4.0.4-gcc-10.1.0
module list

# Pure MPI: 128 MPI ranks/node.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# ============================================================
# Basic parameters
# ============================================================

L="${L:-4}"
J="${J:-1.0}"
GAMMA="${GAMMA:-3.04438}"

#EXE="${EXE:-./projected_vmc_2d_tfising_mpi}"
EXE="${EXE:-../codes/20261206_01/2d_tfising_fast_for_L4_L6/cpp/projected_vmc_2d_tfising_mpi}"
#EXE="${EXE:-../codes/20261206_01/2d_tfising_fast_for_maybe_L8/cpp/projected_vmc_2d_tfising_mpi}"

# ============================================================
# Iterations
# ============================================================

ITER_NONE="${ITER_NONE:-1000}"
ITER_FULL="${ITER_FULL:-2000}"

# Samples per MPI rank
#SAMPLES_NONE="${SAMPLES_NONE:-400}"
#SAMPLES_FULL="${SAMPLES_FULL:-800}"
SAMPLES_NONE="${SAMPLES_NONE:-32}"
SAMPLES_FULL="${SAMPLES_FULL:-64}"

#FINAL_NONE="${FINAL_NONE:-1000}"
#FINAL_FULL="${FINAL_FULL:-5000}"
FINAL_NONE="${FINAL_NONE:-128}"
FINAL_FULL="${FINAL_FULL:-256}"

# ============================================================
# Monte Carlo parameters
# ============================================================

BURNIN="${BURNIN:-500}"
BURNIN_BETWEEN="${BURNIN_BETWEEN:-100}"
SKIP="${SKIP:-32}"
LOCAL_MOVE_PROB="${LOCAL_MOVE_PROB:-0.8}"

# ============================================================
# SR parameters
# ============================================================

SR_DT_NONE="${SR_DT_NONE:-0.01}"
SR_DT_FULL="${SR_DT_FULL:-0.002}"

DIAG_SHIFT_NONE="${DIAG_SHIFT_NONE:-0.02}"
DIAG_SHIFT_FULL="${DIAG_SHIFT_FULL:-0.02}"

MAX_STEP_NONE="${MAX_STEP_NONE:-0.08}"
MAX_STEP_FULL="${MAX_STEP_FULL:-0.05}"

# ============================================================
# Random seed
# ============================================================

SEED="${SEED:-941330}"

# Optional initial parameter file
# Example:
#   INIT_PARAMS=/work/.../params_final.txt sbatch run_ohtaka_tfim_two_stage.sh
INIT_PARAMS="${INIT_PARAMS:-}"

# ============================================================
# Slurm information
# ============================================================

NNODES="${SLURM_NNODES}"
NTASKS="${SLURM_NTASKS}"

# If SLURM_NTASKS is not available for some reason, calculate it.
if [[ -z "${NTASKS}" || "${NTASKS}" -eq 0 ]]; then
  NTASKS=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))
fi

# ============================================================
# Output directories
# ============================================================

STAMP="$(date +%Y%m%d_%H%M%S)"

RUN_ROOT="${RUN_ROOT:-work/ohtaka_L${L}_G${GAMMA}_N${NNODES}_nt${NTASKS}_job${SLURM_JOB_ID}_${STAMP}}"

STAGE1="${RUN_ROOT}/stage1_none"
STAGE2="${RUN_ROOT}/stage2_full"

mkdir -p "${STAGE1}" "${STAGE2}"

# ============================================================
# Checks
# ============================================================

if [[ ! -x "${EXE}" ]]; then
  echo "ERROR: executable not found or not executable:"
  echo "  ${EXE}"
  echo
  echo "Build the executable first."
  exit 1
fi

INIT_ARGS=()

if [[ -n "${INIT_PARAMS}" ]]; then
  if [[ ! -f "${INIT_PARAMS}" ]]; then
    echo "ERROR: INIT_PARAMS does not exist:"
    echo "  ${INIT_PARAMS}"
    exit 1
  fi

  INIT_ARGS=(--params "${INIT_PARAMS}")
fi

# ============================================================
# Information
# ============================================================

echo "============================================================"
echo "2D TFIM two-stage VMC on ISSP System B (ohtaka)"
echo "============================================================"
echo "Job ID           : ${SLURM_JOB_ID}"
echo "Job name         : ${SLURM_JOB_NAME}"
echo "Partition        : ${SLURM_JOB_PARTITION}"
echo "Nodes            : ${NNODES}"
echo "MPI ranks        : ${NTASKS}"
echo "Ranks/node       : ${SLURM_NTASKS_PER_NODE}"
echo "CPUs/rank        : ${SLURM_CPUS_PER_TASK}"
echo
echo "L                : ${L}"
echo "J                : ${J}"
echo "Gamma            : ${GAMMA}"
echo
echo "Stage 1:"
echo "  projection     : none"
echo "  iterations     : ${ITER_NONE}"
echo "  samples/rank   : ${SAMPLES_NONE}"
echo "  total samples  : $((NTASKS * SAMPLES_NONE))"
echo
echo "Stage 2:"
echo "  projection     : full"
echo "  iterations     : ${ITER_FULL}"
echo "  samples/rank   : ${SAMPLES_FULL}"
echo "  total samples  : $((NTASKS * SAMPLES_FULL))"
echo
echo "Run root         : ${RUN_ROOT}"
echo "Executable       : ${EXE}"
echo "============================================================"

# ============================================================
# Stage 1
# No spatial projection
# ============================================================

echo
echo "[stage 1] starting no-projection optimization"

srun \
  --ntasks="${NTASKS}" \
  --cpus-per-task=1 \
  "${EXE}" \
  --L "${L}" \
  --J "${J}" \
  --Gamma "${GAMMA}" \
  "${INIT_ARGS[@]}" \
  --projection none \
  --max-iters "${ITER_NONE}" \
  --samples-per-rank "${SAMPLES_NONE}" \
  --final-samples-per-rank "${FINAL_NONE}" \
  --burnin "${BURNIN}" \
  --burnin-between "${BURNIN_BETWEEN}" \
  --skip "${SKIP}" \
  --local-move-prob "${LOCAL_MOVE_PROB}" \
  --sr-dt "${SR_DT_NONE}" \
  --diag-shift "${DIAG_SHIFT_NONE}" \
  --max-step "${MAX_STEP_NONE}" \
  --seed "${SEED}" \
  --outdir "${STAGE1}" \
  2>&1 | tee "${STAGE1}/run.log"

# ============================================================
# Check Stage 1
# ============================================================

PARAM1="${STAGE1}/params_final.txt"
SUMMARY1="${STAGE1}/summary.txt"

if [[ ! -f "${PARAM1}" || ! -f "${SUMMARY1}" ]]; then
  echo "ERROR: stage 1 did not produce:"
  echo "  ${PARAM1}"
  echo "  ${SUMMARY1}"
  exit 1
fi

FIXED_INDEX="$(awk '$1=="fixed_index" {print $2}' "${SUMMARY1}")"

if [[ -z "${FIXED_INDEX}" ]]; then
  echo "ERROR: could not read fixed_index from:"
  echo "  ${SUMMARY1}"
  exit 1
fi

echo
echo "[stage 1] finished"
echo "[stage 1] fixed_index=${FIXED_INDEX}"

# ============================================================
# Stage 2
# Full spatial projection
# k=(0,0) + A1(C4v)
# ============================================================

echo
echo "[stage 2] starting full-projection optimization"

srun \
  --ntasks="${NTASKS}" \
  --cpus-per-task=1 \
  "${EXE}" \
  --L "${L}" \
  --J "${J}" \
  --Gamma "${GAMMA}" \
  --params "${PARAM1}" \
  --projection full \
  --fix-index "${FIXED_INDEX}" \
  --max-iters "${ITER_FULL}" \
  --samples-per-rank "${SAMPLES_FULL}" \
  --final-samples-per-rank "${FINAL_FULL}" \
  --burnin "${BURNIN}" \
  --burnin-between "${BURNIN_BETWEEN}" \
  --skip "${SKIP}" \
  --local-move-prob "${LOCAL_MOVE_PROB}" \
  --sr-dt "${SR_DT_FULL}" \
  --diag-shift "${DIAG_SHIFT_FULL}" \
  --max-step "${MAX_STEP_FULL}" \
  --seed "$((SEED + 10000000))" \
  --outdir "${STAGE2}" \
  2>&1 | tee "${STAGE2}/run.log"

# ============================================================
# Check Stage 2
# ============================================================

SUMMARY2="${STAGE2}/summary.txt"

if [[ ! -f "${SUMMARY2}" ]]; then
  echo "ERROR: stage 2 did not produce:"
  echo "  ${SUMMARY2}"
  exit 1
fi

# ============================================================
# Combined summary
# ============================================================

{
  echo "2D TFIM two-stage VMC summary"
  echo "L ${L}"
  echo "J ${J}"
  echo "Gamma ${GAMMA}"
  echo "Nodes ${NNODES}"
  echo "MPI_ranks ${NTASKS}"
  echo
  echo "[stage1_none]"
  cat "${SUMMARY1}"
  echo
  echo "[stage2_full]"
  cat "${SUMMARY2}"
} > "${RUN_ROOT}/two_stage_summary.txt"

# ============================================================
# Finished
# ============================================================

echo
echo "============================================================"
echo "Finished."
echo
echo "Stage 1 summary:"
echo "  ${SUMMARY1}"
echo
echo "Stage 2 summary:"
echo "  ${SUMMARY2}"
echo
echo "Combined summary:"
echo "  ${RUN_ROOT}/two_stage_summary.txt"
echo
echo "Final projected params:"
echo "  ${STAGE2}/params_final.txt"
echo "============================================================"
