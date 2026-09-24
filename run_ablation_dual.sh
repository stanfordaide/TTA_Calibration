#!/bin/bash
# =============================================================================
# Reproduces Figure 3 (DualTTA ablation) of
#   "Improving Calibration of Black-Box Radiology AI Using Test-Time Augmentation"
#   (UNSURE workshop @ MICCAI 2026)
#
# Trains DualTTA on restricted augmentation sets, 9 configurations per task:
#   - per type:     all 3 severity levels of ONE type          (6 configs)
#   - per severity: all 6 types at ONE severity level          (3 configs)
# Compared in the figure against the full 18-augmentation run produced by
# run_paper_results.sh.
#
# Run as a SLURM array job (0-8 = ICH, 9-17 = PE):
#   sbatch --array=0-17 run_ablation_dual.sh
# or directly, one configuration at a time:
#   DATASET=ich CONFIG_IDX=0 ./run_ablation_dual.sh
#
# Then generate the figure with:
#   python collect_ablation_results.py
# =============================================================================
#SBATCH --job-name=dual_ablation
#SBATCH --output=logs/ablation_%A_%a.out
#SBATCH --error=logs/ablation_%A_%a.err
#SBATCH --time=3:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-17

set -euo pipefail

# --- Configuration: override these via environment variables ----------------
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/ablation_outputs}"
# Prediction CSVs for each task. These default to the copies shipped in data/, so the
# scripts run straight from a fresh clone. Override to point at your own predictions;
# each root needs validation_inference_csvs_model_{0,1,2} (validation) and
# test_inference_csvs_model_{0,1,2} (test).
ICH_CSV_ROOT="${ICH_CSV_ROOT:-${REPO_DIR}/data/ich}"
PE_CSV_ROOT="${PE_CSV_ROOT:-${REPO_DIR}/data/pe}"
CONDA_ENV="${CONDA_ENV:-}"
CONDA_SH="${CONDA_SH:-}"

if [ -n "$CONDA_ENV" ] && [ -n "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH" "$CONDA_ENV"
fi

AUG_TYPES=(motion noise rotation scaling shearing undersampling)

# Resolve dataset and configuration index from $DATASET/$CONFIG_IDX, else from
# the SLURM array index (0-8 = ICH, 9-17 = PE).
if [ -z "${DATASET:-}" ] || [ -z "${CONFIG_IDX:-}" ]; then
    IDX="${SLURM_ARRAY_TASK_ID:?set DATASET and CONFIG_IDX, or run under sbatch}"
    if [ "$IDX" -lt 9 ]; then DATASET=ich; CONFIG_IDX=$IDX
    else DATASET=pe; CONFIG_IDX=$((IDX - 9)); fi
fi

case "$DATASET" in
    ich) CSV_ROOT="$ICH_CSV_ROOT"; CSV_VAR=ICH_CSV_ROOT ;;
    pe)  CSV_ROOT="$PE_CSV_ROOT";  CSV_VAR=PE_CSV_ROOT ;;
    *)   echo "DATASET must be 'ich' or 'pe', got '$DATASET'" >&2; exit 1 ;;
esac

if [ ! -d "$CSV_ROOT" ]; then
    echo "No prediction CSVs at '$CSV_ROOT'. Set $CSV_VAR to the directory holding the $DATASET predictions." >&2
    exit 1
fi

if [ "$CONFIG_IDX" -lt 6 ]; then
    # One type, all 3 severity levels.
    TYPE=${AUG_TYPES[$CONFIG_IDX]}
    AUG_STR="${TYPE}:1,2,3"
    DIR_NAME="family_${TYPE}"
else
    # All 6 types at one severity level.
    LEVEL=$((CONFIG_IDX - 6 + 1))
    AUG_STR=""
    for t in "${AUG_TYPES[@]}"; do
        if [ -n "$AUG_STR" ]; then AUG_STR="${AUG_STR};${t}:${LEVEL}"
        else AUG_STR="${t}:${LEVEL}"; fi
    done
    DIR_NAME="severity_level_${LEVEL}"
fi

OUTPUT_DIR="${OUTPUT_ROOT}/${DATASET}/${DIR_NAME}"
mkdir -p "$OUTPUT_DIR"

echo "Dataset:       $DATASET"
echo "Config:        $DIR_NAME"
echo "Augmentations: $AUG_STR"
echo "Output:        $OUTPUT_DIR"
echo "Start:         $(date)"

python "${REPO_DIR}/train_tta_weights.py" \
    --val_csv_dir  "${CSV_ROOT}/validation_inference_csvs_model_" \
    --test_csv_dir "${CSV_ROOT}/test_inference_csvs_model_" \
    --val_csv_prefix val_predictions \
    --test_csv_prefix test_predictions \
    --augmentations "$AUG_STR" \
    --output_dir "$OUTPUT_DIR" \
    --epochs 50 \
    --lr 0.01 \
    --batch_size 500 \
    --methods DUAL \
    --use_multiple_seeds \
    --model_indices 0,1,2

echo "End: $(date)"
