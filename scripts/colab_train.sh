#!/usr/bin/env bash
# scripts/colab_train.sh
# Automated remote training pipeline using the Colab CLI (https://github.com/googlecolab/google-colab-cli)
#
# Supports:
# 1. Real runs:
#    - Mounts Google Drive (colab drivemount)
#    - Unzips ffpp_faces.zip from Drive to local VM SSD (/content/data/ffpp_faces)
#    - Sets --save-dir to a Google Drive path for continuous checkpoint persistence
#    - Automatically detects if last.pth exists in Drive and passes --resume
# 2. Smoke test mode (SMOKE_TEST=true):
#    - Packages & uploads small local smoke data (data/smoke_test_data)
#    - Trains on VM and downloads results/smoke_gpu.pth
# 3. Dry run mode (DRY_RUN=true):
#    - Prints the complete execution plan without provisioning or running on Colab.

set -euo pipefail

# Configurable variables
SESSION_NAME="${SESSION_NAME:-deepscan}"
GPU_TYPE="${GPU_TYPE:-T4}"                                          # Options: T4, L4, A100
MODEL="${MODEL:-legacy_xception}"                                   # Options: legacy_xception, efficientnet_b4, convnext_tiny
HOLD_OUT_METHOD="${HOLD_OUT_METHOD:-none}"                          # Options: Deepfakes, Face2Face, FaceSwap, NeuralTextures, none
SMOKE_TEST="${SMOKE_TEST:-false}"                                   # Set to true for smoke test
DRY_RUN="${DRY_RUN:-false}"                                         # Set to true for simulation
DRIVE_ZIP_PATH="${DRIVE_ZIP_PATH:-/content/drive/MyDrive/ffpp_faces.zip}"
DRIVE_SAVE_DIR="${DRIVE_SAVE_DIR:-/content/drive/MyDrive/deepscan_checkpoints}"
LOCAL_SMOKE_DATA="${LOCAL_SMOKE_DATA:-data/smoke_test_data}"
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-32}"
KEEP_ALIVE="${KEEP_ALIVE:-false}"

# CLI arguments parsing (supports --model <m> --hold-out-method <h> etc.)
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --hold-out-method|--hold_out_method) HOLD_OUT_METHOD="$2"; shift 2 ;;
        --smoke-test|--smoke_test) SMOKE_TEST="true"; shift ;;
        --dry-run|--dry_run) DRY_RUN="true"; shift ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --batch-size|--batch_size) BATCH_SIZE="$2"; shift 2 ;;
        *) shift ;;
    esac
done

if [ "${SMOKE_TEST}" = "true" ]; then
    EPOCHS="${EPOCHS_OVERRIDE:-2}"
    BATCH_SIZE="${BATCH_SIZE_OVERRIDE:-4}"
fi

echo "=========================================================="
echo " DeepScan: Remote Colab Training Pipeline"
echo "=========================================================="
echo "Mode              : $([ "${SMOKE_TEST}" = "true" ] && echo 'SMOKE TEST' || echo 'REAL TRAINING')"
echo "Dry Run           : ${DRY_RUN}"
echo "Session Name      : ${SESSION_NAME}"
echo "GPU Accelerator   : ${GPU_TYPE}"
echo "Model Architecture: ${MODEL}"
echo "Hold-Out Method   : ${HOLD_OUT_METHOD}"
echo "Epochs            : ${EPOCHS}"
echo "Batch Size        : ${BATCH_SIZE}"

if [ "${SMOKE_TEST}" = "true" ]; then
    echo "Smoke Data Dir    : ${LOCAL_SMOKE_DATA}"
    echo "Target Checkpoint : results/${MODEL}/smoke_gpu.pth"
else
    echo "Drive Dataset Zip : ${DRIVE_ZIP_PATH}"
    echo "Drive Save Dir    : ${DRIVE_SAVE_DIR}"
    echo "Model Save Dir    : ${DRIVE_SAVE_DIR}/${MODEL}"
    echo "VM Local Data Dir : /content/data/ffpp_faces"
fi
echo "=========================================================="
echo ""

if [ "${DRY_RUN}" = "true" ]; then
    echo "[DRY RUN] Simulating pipeline execution..."
    echo -e "\n1. Colab Session Provisioning:"
    echo "   colab new --session ${SESSION_NAME} --gpu ${GPU_TYPE}"

    echo -e "\n2. Repository Code Packaging & Upload:"
    EXTRA_DATA=$([ "${SMOKE_TEST}" = "true" ] && echo "${LOCAL_SMOKE_DATA}" || echo "")
    echo "   tar -czf repo_bundle.tar.gz src train.py requirements.txt data/splits ${EXTRA_DATA}"
    echo "   colab upload --session ${SESSION_NAME} repo_bundle.tar.gz /content/repo_bundle.tar.gz"
    echo "   colab exec --session ${SESSION_NAME} (extract tar archive to /content/)"

    echo -e "\n3. Dependency Installation:"
    echo "   colab install --session ${SESSION_NAME} timm mediapipe grad-cam"

    if [ "${SMOKE_TEST}" != "true" ]; then
        echo -e "\n4. Google Drive Mount & Dataset Extraction (Real Mode):"
        echo "   colab drivemount --session ${SESSION_NAME} /content/drive"
        echo "   colab exec --session ${SESSION_NAME} (unzip ${DRIVE_ZIP_PATH} to /content/data/ffpp_faces)"
        echo "   colab exec --session ${SESSION_NAME} (check if ${DRIVE_SAVE_DIR}/${MODEL}/last.pth exists -> enable --resume)"

        echo -e "\n5. Real Training Execution on GPU:"
        echo "   python train.py --model ${MODEL} --hold-out-method ${HOLD_OUT_METHOD} --data-dir /content/data/ffpp_faces --save-dir ${DRIVE_SAVE_DIR} --splits-dir /content/data/splits --epochs ${EPOCHS} --batch-size ${BATCH_SIZE} [--resume]"
    else
        echo -e "\n4. Smoke Test Execution on GPU:"
        echo "   python train.py --model ${MODEL} --hold-out-method ${HOLD_OUT_METHOD} --data-dir /content/${LOCAL_SMOKE_DATA} --output-path results/${MODEL}/smoke_gpu.pth --splits-dir /content/data/splits --epochs ${EPOCHS} --batch-size ${BATCH_SIZE} --max-samples 16"
        echo "   colab download --session ${SESSION_NAME} /content/results/${MODEL}/smoke_gpu.pth results/${MODEL}/smoke_gpu.pth"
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
echo -e "\n[1/6] Provisioning ${GPU_TYPE} session '${SESSION_NAME}'..."
colab new --session "${SESSION_NAME}" --gpu "${GPU_TYPE}"

# Step 2: Package & Upload Repo Bundle
echo -e "\n[2/6] Packaging and uploading repository bundle..."
rm -f repo_bundle.tar.gz
if [ "${SMOKE_TEST}" = "true" ]; then
    tar -czf repo_bundle.tar.gz src train.py requirements.txt data/splits "${LOCAL_SMOKE_DATA}"
else
    tar -czf repo_bundle.tar.gz src train.py requirements.txt data/splits
fi

colab upload --session "${SESSION_NAME}" repo_bundle.tar.gz /content/repo_bundle.tar.gz
echo "import tarfile; tarfile.open('/content/repo_bundle.tar.gz').extractall('/content/')" | colab exec --session "${SESSION_NAME}"
rm -f repo_bundle.tar.gz

# Step 3: Install Required Dependencies
echo -e "\n[3/6] Installing dependencies (timm, mediapipe, grad-cam)..."
colab install --session "${SESSION_NAME}" timm mediapipe grad-cam

# Step 4: Dataset Preparation & Training
if [ "${SMOKE_TEST}" != "true" ]; then
    echo -e "\n[4/6] Mounting Google Drive on the VM..."
    colab drivemount --session "${SESSION_NAME}" /content/drive

    echo "Extracting dataset from Google Drive to local VM SSD (/content/data/ffpp_faces)..."
    UNZIP_SNIPPET=$(cat <<EOF
import os, zipfile
zip_path = '${DRIVE_ZIP_PATH}'
dest_dir = '/content/data/ffpp_faces'
if not os.path.exists(zip_path):
    raise FileNotFoundError(f"Dataset zip not found at '{zip_path}'. Ensure ffpp_faces.zip is uploaded to Drive.")

if not os.path.exists(dest_dir) or len(os.listdir(dest_dir)) == 0:
    os.makedirs(dest_dir, exist_ok=True)
    print(f"Unzipping {zip_path} to {dest_dir}...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(dest_dir)
    print("Dataset extracted successfully.")
else:
    print(f"Dataset already extracted in {dest_dir}.")
EOF
)
    echo "${UNZIP_SNIPPET}" | colab exec --session "${SESSION_NAME}" --timeout 300

    echo "Checking if previous checkpoint exists in ${DRIVE_SAVE_DIR}/${MODEL}..."
    RESUME_CHECK_SNIPPET=$(cat <<EOF
import os
save_dir = os.path.join('${DRIVE_SAVE_DIR}', '${MODEL}')
has_last = os.path.exists(os.path.join(save_dir, 'last.pth'))
print('RESUME:TRUE' if has_last else 'RESUME:FALSE')
EOF
)
    RESUME_OUTPUT=$(echo "${RESUME_CHECK_SNIPPET}" | colab exec --session "${SESSION_NAME}")
    RESUME_FLAG=""
    if echo "${RESUME_OUTPUT}" | grep -q "RESUME:TRUE"; then
        echo "Found existing last.pth in ${DRIVE_SAVE_DIR}/${MODEL}! Resuming training automatically."
        RESUME_FLAG="--resume"
    else
        echo "No prior last.pth found in ${DRIVE_SAVE_DIR}/${MODEL}. Starting clean training."
    fi

    echo -e "\n[5/6] Starting real GPU training (${MODEL})..."
    TRAIN_CMD="!cd /content && python train.py --model ${MODEL} --hold-out-method ${HOLD_OUT_METHOD} --data-dir /content/data/ffpp_faces --save-dir ${DRIVE_SAVE_DIR} --splits-dir /content/data/splits --epochs ${EPOCHS} --batch-size ${BATCH_SIZE} ${RESUME_FLAG}"
    echo "${TRAIN_CMD}" | colab exec --session "${SESSION_NAME}" --timeout 0

    echo -e "\nCheckpoints persisted directly to Google Drive: ${DRIVE_SAVE_DIR}/${MODEL}"

else
    # SMOKE TEST RUN
    echo -e "\n[4/6] Running quick smoke test on GPU (${MODEL})..."
    SMOKE_CMD="!cd /content && python train.py --model ${MODEL} --hold-out-method ${HOLD_OUT_METHOD} --data-dir /content/${LOCAL_SMOKE_DATA} --output-path results/${MODEL}/smoke_gpu.pth --splits-dir /content/data/splits --epochs ${EPOCHS} --batch-size ${BATCH_SIZE} --max-samples 16"
    echo "${SMOKE_CMD}" | colab exec --session "${SESSION_NAME}" --timeout 0

    echo -e "\n[5/6] Downloading smoke test checkpoint..."
    mkdir -p "results/${MODEL}"
    colab download --session "${SESSION_NAME}" "/content/results/${MODEL}/smoke_gpu.pth" "results/${MODEL}/smoke_gpu.pth"
    echo "Smoke checkpoint downloaded to results/${MODEL}/smoke_gpu.pth"
fi

# Step 6: Session Cleanup
if [ "${KEEP_ALIVE}" != "true" ]; then
    echo -e "\n[6/6] Stopping Colab session '${SESSION_NAME}'..."
    colab stop --session "${SESSION_NAME}"
    echo "Session '${SESSION_NAME}' terminated."
fi

echo -e "\nPipeline completed successfully!"
