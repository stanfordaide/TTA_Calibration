#!/bin/bash
# =============================================================================
# Reproduces Table 1 and Figure 2 of
#   "Improving Calibration of Black-Box Radiology AI Using Test-Time Augmentation"
#   (UNSURE workshop @ MICCAI 2026)
#
# Trains every aggregation method on 6 augmentation types x 3 severity levels
# (18 augmentations) for both tasks, across 3 model seeds.
#
# Run directly:
#   DATASET=ich ./run_paper_results.sh
# or as a SLURM array job (index 0 = ICH, 1 = PE):
#   sbatch --array=0-1 run_paper_results.sh
#
# Then generate the table and figure with:
#   python calibration_plots.py
# =============================================================================
#SBATCH --job-name=tta_paper
#SBATCH --output=logs/tta_paper_%A_%a.out
#SBATCH --error=logs/tta_paper_%A_%a.err
#SBATCH --time=3:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1

set -euo pipefail

# --- Configuration: override these via environment variables ----------------
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/final_results}"
# Base paths of the prediction CSVs; the model index is appended to each.
# Prediction CSVs for each task. These default to the copies shipped in data/, so the
# scripts run straight from a fresh clone. Override to point at your own predictions;
# each root needs validation_inference_csvs_model_{0,1,2} (validation) and
# test_inference_csvs_model_{0,1,2} (test).
ICH_CSV_ROOT="${ICH_CSV_ROOT:-${REPO_DIR}/data/ich}"
PE_CSV_ROOT="${PE_CSV_ROOT:-${REPO_DIR}/data/pe}"
# Optional: a conda environment to activate before running.
CONDA_ENV="${CONDA_ENV:-}"
CONDA_SH="${CONDA_SH:-}"

if [ -n "$CONDA_ENV" ] && [ -n "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH" "$CONDA_ENV"
fi

# Pick the dataset from $DATASET, or from the SLURM array index.
if [ -z "${DATASET:-}" ]; then
    if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then DATASET=ich; else DATASET=pe; fi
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

# 6 types x 3 severity levels. Note this excludes the 'pixelize' and
# 'translation' types present in earlier experiments but not in the paper.
AUG_STR="motion:1,2,3;noise:1,2,3;rotation:1,2,3;scaling:1,2,3;shearing:1,2,3;undersampling:1,2,3"

OUTPUT_DIR="${OUTPUT_ROOT}/${DATASET}/no_pixelize_translation_0.01_50_nn"
mkdir -p "$OUTPUT_DIR"

echo "Dataset:       $DATASET"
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
    --methods all \
    --use_multiple_seeds \
    --model_indices 0,1,2

echo "End: $(date)"
