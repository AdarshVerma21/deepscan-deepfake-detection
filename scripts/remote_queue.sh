#!/usr/bin/env bash
# scripts/remote_queue.sh
# Unattended Sequential Experiment Queue for DeepScan (runs detached ON Colab VM)
#
# Workflows executed:
# 1. Main:
#    - Train efficientnet_b4 (8 epochs, save dir /content/drive/MyDrive/deepscan_checkpoints)
#    - Train convnext_tiny (8 epochs, save dir /content/drive/MyDrive/deepscan_checkpoints)
#    - Eval legacy_xception, efficientnet_b4, convnext_tiny with --save-scores
# 2. Folds in order: NeuralTextures, Deepfakes, FaceSwap, Face2Face
#    - Per fold, per model in order (legacy_xception, efficientnet_b4, convnext_tiny):
#      * Train with --hold-out-method <fold> --epochs 5 --save-dir .../holdout_<fold> --resume
#      * Eval with --hold-out-method <fold> and --save-scores
#
# Output locations:
# - Checkpoints : /content/drive/MyDrive/deepscan_checkpoints/
# - Results     : /content/drive/MyDrive/deepscan_results/
# - Progress Log: /content/drive/MyDrive/deepscan_results/queue_log.txt
# - Done Marker : /content/drive/MyDrive/deepscan_results/DONE

set -u

START_FROM="${1:-${START_FROM:-1}}"

cd /content || exit 1

DATA_DIR="/content/data/ffpp_faces"
SPLITS_DIR="/content/data/splits"
CHECKPOINTS_DIR="/content/drive/MyDrive/deepscan_checkpoints"
RESULTS_DIR="/content/drive/MyDrive/deepscan_results"
LOG_FILE="${RESULTS_DIR}/queue_log.txt"
DONE_FILE="${RESULTS_DIR}/DONE"

mkdir -p "${RESULTS_DIR}"
mkdir -p "${CHECKPOINTS_DIR}"

log() {
    local ts
    ts=$(date +"%Y-%m-%d %H:%M:%S")
    echo "[$ts] $*" | tee -a "${LOG_FILE}"
}

TOTAL_JOBS=29
CURRENT_JOB=0

run_job() {
    CURRENT_JOB=$((CURRENT_JOB + 1))
    local job_id=$CURRENT_JOB
    local job_type="$1"      # "train" or "eval"
    local job_desc="$2"
    local target_file="$3"   # file to check for skipping (JSON for eval)
    shift 3
    local cmd=("$@")

    if [ "$job_id" -lt "$START_FROM" ]; then
        log "[Job ${job_id}/${TOTAL_JOBS}] SKIPPED (before StartFrom=${START_FROM}): ${job_desc}"
        return 0
    fi

    if [ "$job_type" = "eval" ] && [ -n "$target_file" ] && [ -f "$target_file" ]; then
        log "[Job ${job_id}/${TOTAL_JOBS}] SKIPPED (JSON already exists at ${target_file}): ${job_desc}"
        return 0
    fi

    local attempt=1
    local max_attempts=3
    local success=false

    while [ $attempt -le $max_attempts ]; do
        log "[Job ${job_id}/${TOTAL_JOBS}] START (Attempt ${attempt}/${max_attempts}): ${job_desc}"
        log "  Executing: ${cmd[*]}"
        
        if "${cmd[@]}"; then
            log "[Job ${job_id}/${TOTAL_JOBS}] SUCCESS: ${job_desc}"
            success=true
            break
        else
            local code=$?
            log "[Job ${job_id}/${TOTAL_JOBS}] WARNING: Attempt ${attempt} failed with exit code ${code}."
            if [ $attempt -lt $max_attempts ]; then
                log "  Waiting 15s before retry..."
                sleep 15
            fi
            attempt=$((attempt + 1))
        fi
    done

    if [ "$success" = "false" ]; then
        log "[Job ${job_id}/${TOTAL_JOBS}] FAILED: ${job_desc} failed after ${max_attempts} attempts. Continuing queue."
    fi
}

log "============================================================"
log "Starting DeepScan Unattended Remote Queue (Total Jobs: ${TOTAL_JOBS})"
log "Start From Job: ${START_FROM}"
log "Results Dir   : ${RESULTS_DIR}"
log "============================================================"

# ============================================================
# PHASE 1: MAIN BENCHMARK RUNS
# ============================================================

# Job 1: Train efficientnet_b4 (8 epochs)
run_job "train" "Main Training: efficientnet_b4 (8 epochs)" "" \
    python train.py --model efficientnet_b4 --data-dir "${DATA_DIR}" --save-dir "${CHECKPOINTS_DIR}" --splits-dir "${SPLITS_DIR}" --epochs 8 --batch-size 32 --resume

# Job 2: Train convnext_tiny (8 epochs)
run_job "train" "Main Training: convnext_tiny (8 epochs)" "" \
    python train.py --model convnext_tiny --data-dir "${DATA_DIR}" --save-dir "${CHECKPOINTS_DIR}" --splits-dir "${SPLITS_DIR}" --epochs 8 --batch-size 32 --resume

# Job 3: Eval legacy_xception with --save-scores
run_job "eval" "Main Evaluation: legacy_xception" "${RESULTS_DIR}/eval_legacy_xception.json" \
    python scripts/eval_cross.py --model legacy_xception --checkpoint "${CHECKPOINTS_DIR}/legacy_xception/best_model.pth" --ffpp-dir "${DATA_DIR}" --splits-dir "${SPLITS_DIR}" --output-json "${RESULTS_DIR}/eval_legacy_xception.json" --save-scores "${RESULTS_DIR}/scores_legacy_xception.csv" --batch-size 32

# Job 4: Eval efficientnet_b4 with --save-scores
run_job "eval" "Main Evaluation: efficientnet_b4" "${RESULTS_DIR}/eval_efficientnet_b4.json" \
    python scripts/eval_cross.py --model efficientnet_b4 --checkpoint "${CHECKPOINTS_DIR}/efficientnet_b4/best_model.pth" --ffpp-dir "${DATA_DIR}" --splits-dir "${SPLITS_DIR}" --output-json "${RESULTS_DIR}/eval_efficientnet_b4.json" --save-scores "${RESULTS_DIR}/scores_efficientnet_b4.csv" --batch-size 32

# Job 5: Eval convnext_tiny with --save-scores
run_job "eval" "Main Evaluation: convnext_tiny" "${RESULTS_DIR}/eval_convnext_tiny.json" \
    python scripts/eval_cross.py --model convnext_tiny --checkpoint "${CHECKPOINTS_DIR}/convnext_tiny/best_model.pth" --ffpp-dir "${DATA_DIR}" --splits-dir "${SPLITS_DIR}" --output-json "${RESULTS_DIR}/eval_convnext_tiny.json" --save-scores "${RESULTS_DIR}/scores_convnext_tiny.csv" --batch-size 32

# ============================================================
# PHASE 2: CROSS-MANIPULATION GENERALIZATION FOLDS
# Folds order: NeuralTextures, Deepfakes, FaceSwap, Face2Face
# Per fold, models in order: legacy_xception, efficientnet_b4, convnext_tiny
# ============================================================

FOLDS=("NeuralTextures" "Deepfakes" "FaceSwap" "Face2Face")
MODELS=("legacy_xception" "efficientnet_b4" "convnext_tiny")

for fold in "${FOLDS[@]}"; do
    fold_save_dir="${CHECKPOINTS_DIR}/holdout_${fold}"
    mkdir -p "${fold_save_dir}"

    for model in "${MODELS[@]}"; do
        # Train fold
        run_job "train" "Fold ${fold} Training: ${model} (5 epochs)" "" \
            python train.py --model "${model}" --hold-out-method "${fold}" --data-dir "${DATA_DIR}" --save-dir "${fold_save_dir}" --splits-dir "${SPLITS_DIR}" --epochs 5 --batch-size 32 --resume

        # Eval fold
        eval_json="${RESULTS_DIR}/eval_${model}_holdout_${fold}.json"
        scores_csv="${RESULTS_DIR}/scores_${model}_holdout_${fold}.csv"
        ckpt_path="${fold_save_dir}/${model}/best_model.pth"

        run_job "eval" "Fold ${fold} Evaluation: ${model}" "${eval_json}" \
            python scripts/eval_cross.py --model "${model}" --hold-out-method "${fold}" --checkpoint "${ckpt_path}" --ffpp-dir "${DATA_DIR}" --splits-dir "${SPLITS_DIR}" --output-json "${eval_json}" --save-scores "${scores_csv}" --batch-size 32
    done
done

log "============================================================"
log "ALL QUEUE JOBS COMPLETED."
log "============================================================"
echo "DONE" > "${DONE_FILE}"
log "DONE"
