#!/usr/bin/env bash
# scripts/remote_robustness.sh
# Unattended Sequential Robustness Benchmark for DeepScan (runs detached ON Colab VM)
#
# Models evaluated across 9 perturbation conditions:
# - legacy_xception
# - efficientnet_b4
# - convnext_tiny
#
# Checkpoint locations:
# - /content/drive/MyDrive/deepscan_checkpoints/<model>/best_model.pth
#
# Output locations:
# - Summary JSONs: /content/drive/MyDrive/deepscan_results/robustness_<model>.json
# - Score CSVs   : /content/drive/MyDrive/deepscan_results/robust_scores/<model>_<condition>.csv
# - Progress Log : /content/drive/MyDrive/deepscan_results/robustness_log.txt
# - Done Marker  : /content/drive/MyDrive/deepscan_results/ROBUST_DONE

set -u

START_FROM="${1:-${START_FROM:-1}}"

cd /content || exit 1

DATA_DIR="/content/data/ffpp_faces"
SPLITS_DIR="/content/data/splits"
CHECKPOINTS_BASE="/content/drive/MyDrive/deepscan_checkpoints"
RESULTS_DIR="/content/drive/MyDrive/deepscan_results"
ROBUST_SCORES_DIR="${RESULTS_DIR}/robust_scores"
LOG_FILE="${RESULTS_DIR}/robustness_log.txt"
DONE_FILE="${RESULTS_DIR}/ROBUST_DONE"

mkdir -p "${RESULTS_DIR}"
mkdir -p "${ROBUST_SCORES_DIR}"

log() {
    local ts
    ts=$(date +"%Y-%m-%d %H:%M:%S")
    echo "[$ts] $*" | tee -a "${LOG_FILE}"
}

MODELS=("legacy_xception" "efficientnet_b4" "convnext_tiny")
TOTAL_JOBS=${#MODELS[@]}
CURRENT_JOB=0

run_robustness_job() {
    CURRENT_JOB=$((CURRENT_JOB + 1))
    local job_id=$CURRENT_JOB
    local model_name="$1"
    local ckpt_path="${CHECKPOINTS_BASE}/${model_name}/best_model.pth"
    local target_json="${RESULTS_DIR}/robustness_${model_name}.json"

    if [ "$job_id" -lt "$START_FROM" ]; then
        log "[Robustness Job ${job_id}/${TOTAL_JOBS}] SKIPPED (before StartFrom=${START_FROM}): ${model_name}"
        return 0
    fi

    if [ -f "$target_json" ]; then
        log "[Robustness Job ${job_id}/${TOTAL_JOBS}] SKIPPED (JSON already exists at ${target_json}): ${model_name}"
        return 0
    fi

    if [ ! -f "$ckpt_path" ]; then
        log "[Robustness Job ${job_id}/${TOTAL_JOBS}] ERROR: Checkpoint not found at ${ckpt_path}!"
        return 1
    fi

    local cmd=(
        python scripts/robustness.py
        --model "$model_name"
        --checkpoint "$ckpt_path"
        --ffpp-dir "$DATA_DIR"
        --splits-dir "$SPLITS_DIR"
        --output-json "$target_json"
        --save-scores-dir "$ROBUST_SCORES_DIR"
        --batch-size 32
    )

    local attempt=1
    local max_attempts=3
    local success=false

    while [ $attempt -le $max_attempts ]; do
        log "[Robustness Job ${job_id}/${TOTAL_JOBS}] START (Attempt ${attempt}/${max_attempts}): ${model_name}"
        log "  Executing: ${cmd[*]}"

        if "${cmd[@]}"; then
            log "[Robustness Job ${job_id}/${TOTAL_JOBS}] SUCCESS: ${model_name} robustness evaluation completed."
            success=true
            break
        else
            local code=$?
            log "[Robustness Job ${job_id}/${TOTAL_JOBS}] WARNING: Attempt ${attempt} failed with exit code ${code}."
            if [ $attempt -lt $max_attempts ]; then
                log "  Waiting 15s before retry..."
                sleep 15
            fi
            attempt=$((attempt + 1))
        fi
    done

    if [ "$success" = "false" ]; then
        log "[Robustness Job ${job_id}/${TOTAL_JOBS}] FAILED: ${model_name} failed after ${max_attempts} attempts. Continuing queue."
    fi
}

log "============================================================"
log "Starting DeepScan Unattended Robustness Benchmark (Total Models: ${TOTAL_JOBS})"
log "Start From Job: ${START_FROM}"
log "Results Dir   : ${RESULTS_DIR}"
log "Scores Dir    : ${ROBUST_SCORES_DIR}"
log "Checkpoints   : ${CHECKPOINTS_BASE}"
log "============================================================"

for m in "${MODELS[@]}"; do
    run_robustness_job "$m"
done

log "============================================================"
log "All robustness benchmark evaluations completed!"
log "Writing DONE marker: ${DONE_FILE}"
date > "${DONE_FILE}"
log "ROBUST_DONE marker written successfully."
log "============================================================"
