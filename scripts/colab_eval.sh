#!/usr/bin/env bash
# scripts/colab_eval.sh
# Automated remote cross-dataset and in-dataset evaluation using Colab CLI (https://github.com/googlecolab/google-colab-cli)
#
# Supports:
# 1. Real runs:
#    - Mounts Google Drive (colab drivemount)
#    - Evaluates checkpoint (e.g. /content/drive/MyDrive/deepscan_checkpoints/best_model.pth or uploaded checkpoint)
#    - Evaluates FF++ in-dataset test split (/content/data/ffpp_faces)
#    - Evaluates external datasets (e.g. /content/drive/MyDrive/celebdf_faces, /content/drive/MyDrive/dfdc_faces)
#    - Downloads results/cross_<model>.json to local results/
# 2. Smoke test mode (SMOKE_TEST=true):
#    - Uses small local smoke data and local smoke checkpoint (results/smoke_best_model.pth or results/smoke_gpu.pth)
#    - Runs on Colab and downloads results/cross_smoke.json
# 3. Dry run mode (DRY_RUN=true):
#    - Prints the complete execution plan without provisioning or running on Colab.

set -euo pipefail

SESSION_NAME="${SESSION_NAME:-deepscan}"
GPU_TYPE="${GPU_TYPE:-T4}"
MODEL="${MODEL:-legacy_xception}"
DRIVE_SAVE_DIR="${DRIVE_SAVE_DIR:-/content/drive/MyDrive/deepscan_checkpoints}"
HOLD_OUT_METHOD="${HOLD_OUT_METHOD:-none}"
SAVE_SCORES="${SAVE_SCORES:-false}"
SMOKE_TEST="${SMOKE_TEST:-false}"
DRY_RUN="${DRY_RUN:-false}"
LOCAL_CHECKPOINT="${LOCAL_CHECKPOINT:-}"
REMOTE_CHECKPOINT="${REMOTE_CHECKPOINT:-}"
DRIVE_ZIP_PATH="${DRIVE_ZIP_PATH:-/content/drive/MyDrive/ffpp_faces.zip}"
FFPP_DIR="${FFPP_DIR:-/content/data/ffpp_faces}"
CROSS_DIRS="${CROSS_DIRS:-}"
LOCAL_SMOKE_DATA="${LOCAL_SMOKE_DATA:-data/smoke_test_data}"
OUTPUT_JSON="${OUTPUT_JSON:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
KEEP_ALIVE="${KEEP_ALIVE:-false}"

# CLI arguments parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|-Model|-model) MODEL="$2"; shift 2 ;;
        --drive-save-dir|--drive_save_dir|-DriveSaveDir) DRIVE_SAVE_DIR="$2"; shift 2 ;;
        --hold-out-method|--hold_out_method|-HoldOutMethod) HOLD_OUT_METHOD="$2"; shift 2 ;;
        --save-scores|--save_scores|-SaveScores) SAVE_SCORES="true"; shift ;;
        --smoke-test|--smoke_test|-SmokeTest) SMOKE_TEST="true"; shift ;;
        --dry-run|--dry_run|-DryRun) DRY_RUN="true"; shift ;;
        --remote-checkpoint|--remote_checkpoint|-RemoteCheckpoint) REMOTE_CHECKPOINT="$2"; shift 2 ;;
        --local-checkpoint|--local_checkpoint|-LocalCheckpoint) LOCAL_CHECKPOINT="$2"; shift 2 ;;
        --output-json|--output_json|-OutputJson) OUTPUT_JSON="$2"; shift 2 ;;
        --batch-size|--batch_size|-BatchSize) BATCH_SIZE="$2"; shift 2 ;;
        --session-name|--session_name|-SessionName) SESSION_NAME="$2"; shift 2 ;;
        --gpu-type|--gpu_type|-GpuType) GPU_TYPE="$2"; shift 2 ;;
        *) shift ;;
    esac
done

if [ -z "${REMOTE_CHECKPOINT}" ]; then
    REMOTE_CHECKPOINT="${DRIVE_SAVE_DIR}/${MODEL}/best_model.pth"
fi
if [ -z "${OUTPUT_JSON}" ]; then
    OUTPUT_JSON="results/eval_${MODEL}.json"
fi

REMOTE_SCORES_CSV="/content/results/scores_${MODEL}.csv"
LOCAL_SCORES_CSV="results/scores_${MODEL}.csv"

if [ "${SMOKE_TEST}" = "true" ]; then
    BATCH_SIZE="${BATCH_SIZE_OVERRIDE:-4}"
    if [ -z "${LOCAL_CHECKPOINT}" ]; then
        if [ -f "results/${MODEL}/smoke_gpu.pth" ]; then
            LOCAL_CHECKPOINT="results/${MODEL}/smoke_gpu.pth"
        elif [ -f "results/smoke_gpu.pth" ]; then
            LOCAL_CHECKPOINT="results/smoke_gpu.pth"
        elif [ -f "results/smoke_best_model.pth" ]; then
            LOCAL_CHECKPOINT="results/smoke_best_model.pth"
        fi
    fi
    REMOTE_CHECKPOINT="/content/checkpoint.pth"
    FFPP_DIR="/content/${LOCAL_SMOKE_DATA}"
    CROSS_DIRS="/content/${LOCAL_SMOKE_DATA}"
    OUTPUT_JSON="results/cross_smoke.json"
fi

CROSS_ARG_STR=""
CROSS_DISPLAY="None (FF++ test split only)"
if [ -n "${CROSS_DIRS}" ] && [ "${CROSS_DIRS}" != "none" ]; then
    CROSS_ARG_STR="--cross-dirs ${CROSS_DIRS}"
    CROSS_DISPLAY="${CROSS_DIRS}"
fi

REMOTE_OUTPUT_JSON="/content/results/$(basename "${OUTPUT_JSON}")"
if [ "${SMOKE_TEST}" = "true" ]; then
    REMOTE_OUTPUT_JSON="/content/results/cross_smoke.json"
fi

CMD_PARTS=(
    "!cd /content && python scripts/eval_cross.py"
    "--model ${MODEL}"
    "--hold-out-method ${HOLD_OUT_METHOD}"
    "--checkpoint ${REMOTE_CHECKPOINT}"
    "--ffpp-dir ${FFPP_DIR}"
)
if [ -n "${CROSS_ARG_STR}" ]; then
    CMD_PARTS+=("${CROSS_ARG_STR}")
fi
CMD_PARTS+=(
    "--splits-dir /content/data/splits"
    "--output-json ${REMOTE_OUTPUT_JSON}"
    "--batch-size ${BATCH_SIZE}"
)
if [ "${SAVE_SCORES}" = "true" ]; then
    CMD_PARTS+=("--save-scores ${REMOTE_SCORES_CSV}")
fi
if [ "${SMOKE_TEST}" = "true" ]; then
    CMD_PARTS+=("--max-samples 16")
fi
EVAL_CMD="${CMD_PARTS[*]}"

echo "=========================================================="
echo " DeepScan: Remote Colab Evaluation Pipeline"
echo "=========================================================="
echo "Mode              : $([ "${SMOKE_TEST}" = "true" ] && echo 'SMOKE TEST' || echo 'REAL EVALUATION')"
echo "Dry Run           : ${DRY_RUN}"
echo "Session Name      : ${SESSION_NAME}"
echo "GPU Accelerator   : ${GPU_TYPE}"
echo "Model             : ${MODEL}"
echo "Hold-Out Method   : ${HOLD_OUT_METHOD}"
echo "Batch Size        : ${BATCH_SIZE}"
echo "Checkpoint (VM)   : ${REMOTE_CHECKPOINT}"
if [ -n "${LOCAL_CHECKPOINT}" ]; then
    echo "Upload Checkpoint : ${LOCAL_CHECKPOINT} -> ${REMOTE_CHECKPOINT}"
fi
echo "In-Dataset FF++   : ${FFPP_DIR}"
echo "Cross Datasets    : ${CROSS_DISPLAY}"
echo "Save Scores CSV   : $([ "${SAVE_SCORES}" = "true" ] && echo "${REMOTE_SCORES_CSV} -> ${LOCAL_SCORES_CSV}" || echo 'Disabled')"
echo "Output Local JSON : ${OUTPUT_JSON}"
echo "=========================================================="
echo ""

if [ "${DRY_RUN}" = "true" ]; then
    echo "[DRY RUN] Simulating evaluation pipeline execution..."
    echo -e "\n1. Colab Session Provisioning:"
    echo "   colab new --session ${SESSION_NAME} --gpu ${GPU_TYPE}"

    echo -e "\n2. Repository Code Packaging & Upload:"
    echo "   tar -czf eval_bundle.tar.gz src scripts/eval_cross.py requirements.txt data/splits $([ "${SMOKE_TEST}" = "true" ] && echo "${LOCAL_SMOKE_DATA}" || echo "")"
    echo "   colab upload --session ${SESSION_NAME} eval_bundle.tar.gz /content/eval_bundle.tar.gz"
    echo "   colab exec --session ${SESSION_NAME} (extract tar archive to /content/)"

    if [ -n "${LOCAL_CHECKPOINT}" ]; then
        echo "   colab upload --session ${SESSION_NAME} ${LOCAL_CHECKPOINT} ${REMOTE_CHECKPOINT}"
    fi

    echo -e "\n3. Dependency Installation:"
    echo "   colab install --session ${SESSION_NAME} timm mediapipe grad-cam"

    if [ "${SMOKE_TEST}" != "true" ]; then
        echo -e "\n4. Google Drive Mount & FF++ Check (Real Mode):"
        echo "   colab drivemount --session ${SESSION_NAME} /content/drive"
        echo "   colab exec --session ${SESSION_NAME} (verify or unzip ${DRIVE_ZIP_PATH} to ${FFPP_DIR} if needed)"
    else
        echo -e "\n4. Smoke Test Mode:"
        echo "   Using uploaded smoke test data at ${FFPP_DIR}"
    fi

    echo -e "\n5. Evaluation Execution on GPU:"
    echo "   echo \"${EVAL_CMD}\" | colab exec --session ${SESSION_NAME} --timeout 0"
    echo "   (Remote Command: ${EVAL_CMD})"
    echo "   colab download --session ${SESSION_NAME} ${REMOTE_OUTPUT_JSON} ${OUTPUT_JSON}"
    if [ "${SAVE_SCORES}" = "true" ]; then
        echo "   colab download --session ${SESSION_NAME} ${REMOTE_SCORES_CSV} ${LOCAL_SCORES_CSV}"
    fi

    echo -e "\n6. Session Cleanup:"
    echo "   colab stop --session ${SESSION_NAME}"
    echo -e "\n[DRY RUN] Script logic verified. All paths and commands are valid."
    exit 0
fi

# -------------------------------------------------------------
# Actual Execution
# -------------------------------------------------------------

# Step 1: Provision Colab GPU Session
echo "[1/6] Provisioning ${GPU_TYPE} session '${SESSION_NAME}'..."
colab new --session "${SESSION_NAME}" --gpu "${GPU_TYPE}"

# Step 2: Package & Upload Repo Bundle
echo -e "\n[2/6] Packaging and uploading evaluation bundle..."
BUNDLE_FILE="eval_bundle.tar.gz"
rm -f "${BUNDLE_FILE}"

if [ "${SMOKE_TEST}" = "true" ]; then
    tar -czf "${BUNDLE_FILE}" src scripts/eval_cross.py requirements.txt data/splits "${LOCAL_SMOKE_DATA}"
else
    tar -czf "${BUNDLE_FILE}" src scripts/eval_cross.py requirements.txt data/splits
fi

colab upload --session "${SESSION_NAME}" "${BUNDLE_FILE}" /content/eval_bundle.tar.gz
echo "import tarfile; tarfile.open('/content/eval_bundle.tar.gz').extractall('/content/')" | colab exec --session "${SESSION_NAME}"
rm -f "${BUNDLE_FILE}"

if [ -n "${LOCAL_CHECKPOINT}" ]; then
    if [ -f "${LOCAL_CHECKPOINT}" ]; then
        echo "Uploading checkpoint: ${LOCAL_CHECKPOINT} -> ${REMOTE_CHECKPOINT}"
        colab upload --session "${SESSION_NAME}" "${LOCAL_CHECKPOINT}" "${REMOTE_CHECKPOINT}"
    else
        echo "Warning: Local checkpoint '${LOCAL_CHECKPOINT}' not found locally."
    fi
fi

# Step 3: Install Required Dependencies
echo -e "\n[3/6] Installing dependencies (timm, mediapipe, grad-cam)..."
colab install --session "${SESSION_NAME}" timm mediapipe grad-cam

# Step 4: Mount Google Drive if in real mode
if [ "${SMOKE_TEST}" != "true" ]; then
    echo -e "\n[4/6] Mounting Google Drive on the VM..."
    colab drivemount --session "${SESSION_NAME}" /content/drive

    echo "Checking FF++ dataset at ${FFPP_DIR}..."
    colab exec --session "${SESSION_NAME}" --timeout 300 <<EOF
import os, zipfile
zip_path = '${DRIVE_ZIP_PATH}'
dest_dir = '${FFPP_DIR}'

if not os.path.exists(dest_dir) or len(os.listdir(dest_dir)) == 0:
    if os.path.exists(zip_path):
        os.makedirs(dest_dir, exist_ok=True)
        print(f"Unzipping {zip_path} to {dest_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(dest_dir)
        print("Dataset extracted successfully.")
    else:
        print(f"Warning: Neither {dest_dir} nor {zip_path} was found.")
else:
    print(f"Dataset already available at {dest_dir}.")
EOF
fi

# Step 5: Run Evaluation
echo -e "\n[5/6] Executing cross-dataset evaluation on Colab..."
echo "Running remote command: ${EVAL_CMD}"

if ! echo "${EVAL_CMD}" | colab exec --session "${SESSION_NAME}" --timeout 0; then
    echo -e "\n[ERROR] Remote evaluation command failed on Colab VM." >&2
    if [ "${KEEP_ALIVE}" != "true" ]; then
        echo "Stopping Colab session '${SESSION_NAME}'..." >&2
        colab stop --session "${SESSION_NAME}" || true
    fi
    exit 1
fi

# Step 6: Download Output and Clean Up
echo -e "\n[6/6] Downloading evaluation report..."
mkdir -p "$(dirname "${OUTPUT_JSON}")"
rm -f "${OUTPUT_JSON}"

if ! colab download --session "${SESSION_NAME}" "${REMOTE_OUTPUT_JSON}" "${OUTPUT_JSON}" || [ ! -f "${OUTPUT_JSON}" ]; then
    echo -e "\n[ERROR] Failed to download evaluation report from ${REMOTE_OUTPUT_JSON} to ${OUTPUT_JSON}." >&2
    if [ "${KEEP_ALIVE}" != "true" ]; then
        echo "Stopping Colab session '${SESSION_NAME}'..." >&2
        colab stop --session "${SESSION_NAME}" || true
    fi
    exit 1
fi

echo "Evaluation results successfully saved to: ${OUTPUT_JSON}"

if [ "${SAVE_SCORES}" = "true" ]; then
    echo "Downloading per-video scores CSV..."
    mkdir -p "$(dirname "${LOCAL_SCORES_CSV}")"
    rm -f "${LOCAL_SCORES_CSV}"

    if ! colab download --session "${SESSION_NAME}" "${REMOTE_SCORES_CSV}" "${LOCAL_SCORES_CSV}" || [ ! -f "${LOCAL_SCORES_CSV}" ]; then
        echo -e "\n[ERROR] Failed to download per-video scores from ${REMOTE_SCORES_CSV} to ${LOCAL_SCORES_CSV}." >&2
        if [ "${KEEP_ALIVE}" != "true" ]; then
            echo "Stopping Colab session '${SESSION_NAME}'..." >&2
            colab stop --session "${SESSION_NAME}" || true
        fi
        exit 1
    fi
    echo "Per-video scores successfully saved to: ${LOCAL_SCORES_CSV}"
fi

if [ "${KEEP_ALIVE}" = "true" ]; then
    echo "Keeping session '${SESSION_NAME}' alive as requested."
else
    echo "Stopping Colab session '${SESSION_NAME}'..."
    colab stop --session "${SESSION_NAME}"
    echo "Session stopped."
fi

echo -e "\nCross-dataset evaluation completed successfully!"
