#!/usr/bin/env bash
# scripts/colab_train.sh
# Automated remote training pipeline using the Colab CLI (https://github.com/googlecolab/google-colab-cli)

set -euo pipefail

# Configurable variables
SESSION_NAME="${SESSION_NAME:-deepscan}"
GPU_TYPE="${GPU_TYPE:-T4}"                              # Options: T4, L4, A100
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-data/smoke_test_data}" # Change to data/ffpp_faces for full training
SAVE_DIR="${SAVE_DIR:-results}"                         # Can be /content/drive/MyDrive/... if Drive mounted
EPOCHS="${EPOCHS:-2}"                                   # Change to 8 for full training
BATCH_SIZE="${BATCH_SIZE:-4}"                           # Change to 32 for full training
RESUME="${RESUME:-false}"                               # Set to true to continue from last.pth
KEEP_ALIVE="${KEEP_ALIVE:-false}"

echo "=========================================================="
echo " DeepScan: Remote Colab Training Pipeline"
echo "=========================================================="
echo "Session Name      : ${SESSION_NAME}"
echo "GPU Accelerator   : ${GPU_TYPE}"
echo "Local Data Path   : ${LOCAL_DATA_DIR}"
echo "Save Directory    : ${SAVE_DIR}"
echo "Epochs            : ${EPOCHS}"
echo "Batch Size        : ${BATCH_SIZE}"
echo "Resume            : ${RESUME}"
echo "=========================================================="

# Step 1: Provision Colab GPU Session
echo -e "\n[1/6] Provisioning ${GPU_TYPE} session '${SESSION_NAME}'..."
colab new --session "${SESSION_NAME}" --gpu "${GPU_TYPE}"

# Step 2: Bundle repository files and dataset
echo -e "\n[2/6] Packaging repository files and data into repo_bundle.tar.gz..."
rm -f repo_bundle.tar.gz
tar -czf repo_bundle.tar.gz src train.py requirements.txt "${LOCAL_DATA_DIR}"

# Step 3: Upload bundle to Colab VM
echo -e "\n[3/6] Uploading bundle to Colab VM..."
colab upload --session "${SESSION_NAME}" repo_bundle.tar.gz /content/repo_bundle.tar.gz

# Step 4: Extract bundle on remote machine
echo -e "\n[4/6] Extracting files on remote VM..."
echo "import tarfile; tarfile.open('/content/repo_bundle.tar.gz').extractall('/content/')" | colab exec --session "${SESSION_NAME}"

# Step 5: Install required dependencies on remote machine (skips torch/torchvision already present)
echo -e "\n[5/6] Installing dependencies (timm, mediapipe, grad-cam)..."
colab install --session "${SESSION_NAME}" timm mediapipe grad-cam

# Step 6: Run training on GPU
echo -e "\n[6/6] Executing train.py on GPU accelerator..."
REMOTE_DATA="/content/${LOCAL_DATA_DIR}"
REMOTE_SAVE_DIR="${SAVE_DIR}"
if [[ ! "${REMOTE_SAVE_DIR}" == /* ]]; then
  REMOTE_SAVE_DIR="/content/${REMOTE_SAVE_DIR}"
fi

RESUME_ARG=""
if [ "${RESUME}" = "true" ]; then
  RESUME_ARG="--resume"
fi

TRAIN_CMD="!cd /content && python train.py --data-dir ${REMOTE_DATA} --save-dir ${REMOTE_SAVE_DIR} --epochs ${EPOCHS} --batch-size ${BATCH_SIZE} ${RESUME_ARG}"
echo "${TRAIN_CMD}" | colab exec --session "${SESSION_NAME}" --timeout 0

# Step 7: Download trained checkpoints
echo -e "\n[7/7] Downloading trained checkpoint from Colab VM..."
mkdir -p results
colab download --session "${SESSION_NAME}" "${REMOTE_SAVE_DIR}/best_model.pth" "results/best_model_gpu.pth" || true
colab download --session "${SESSION_NAME}" "${REMOTE_SAVE_DIR}/last.pth" "results/last_gpu.pth" || true

# Cleanup
if [ "${KEEP_ALIVE}" != "true" ]; then
    echo -e "\nStopping Colab session '${SESSION_NAME}'..."
    colab stop --session "${SESSION_NAME}"
fi

rm -f repo_bundle.tar.gz
echo -e "\nPipeline completed successfully!"
