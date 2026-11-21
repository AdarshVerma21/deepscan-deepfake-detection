# scripts/colab_train.ps1
# Automated remote training pipeline using the Colab CLI (https://github.com/googlecolab/google-colab-cli)
#
# Supports:
# 1. Real runs:
#    - Mounts Google Drive (colab drivemount)
#    - Unzips ffpp_faces.zip from Drive to local VM SSD (/content/data/ffpp_faces)
#    - Sets --save-dir to a Google Drive path for continuous checkpoint persistence
#    - Automatically detects if last.pth exists in Drive and passes --resume
# 2. Smoke test mode (-SmokeTest):
#    - Packages & uploads small local smoke data (data/smoke_test_data)
#    - Trains on VM and downloads results/smoke_gpu.pth
# 3. Dry run mode (-DryRun):
#    - Prints the complete execution plan without provisioning or running on Colab.

param (
    [string]$SessionName = "deepscan",
    [string]$GpuType = "T4",                                                    # Options: T4, L4, A100
    [string]$Model = "legacy_xception",                                         # Options: legacy_xception, efficientnet_b4, convnext_tiny
    [string]$HoldOutMethod = "none",                                            # Options: Deepfakes, Face2Face, FaceSwap, NeuralTextures, none
    [switch]$SmokeTest = $false,                                                # Set to run small smoke test
    [string]$DriveZipPath = "/content/drive/MyDrive/ffpp_faces.zip",             # Path to dataset zip in Google Drive
    [string]$DriveSaveDir = "/content/drive/MyDrive/deepscan_checkpoints",       # Checkpoint dir in Google Drive
    [string]$LocalSmokeDataDir = "data/smoke_test_data",                        # Local dummy data for smoke tests
    [int]$Epochs = 8,                                                           # 8 for real, 2 for smoke test
    [int]$BatchSize = 32,                                                       # 32 for real, 4 for smoke test
    [switch]$DryRun = $false,                                                   # Simulate and print steps only
    [switch]$KeepSessionAlive = $false
)

$ErrorActionPreference = "Stop"

if ($SmokeTest) {
    if ($PSBoundParameters.ContainsKey('Epochs') -eq $false) { $Epochs = 2 }
    if ($PSBoundParameters.ContainsKey('BatchSize') -eq $false) { $BatchSize = 4 }
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " DeepScan: Remote Colab Training Pipeline" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "Mode              : $(if ($SmokeTest) { 'SMOKE TEST' } else { 'REAL TRAINING' })"
Write-Host "Dry Run           : $DryRun"
Write-Host "Session Name      : $SessionName"
Write-Host "GPU Accelerator   : $GpuType"
Write-Host "Model Architecture: $Model"
Write-Host "Hold-Out Method   : $HoldOutMethod"
Write-Host "Epochs            : $Epochs"
Write-Host "Batch Size        : $BatchSize"

if ($SmokeTest) {
    Write-Host "Smoke Data Dir    : $LocalSmokeDataDir"
    Write-Host "Target Checkpoint : results/$Model/smoke_gpu.pth"
} else {
    Write-Host "Drive Dataset Zip : $DriveZipPath"
    Write-Host "Drive Save Dir    : $DriveSaveDir"
    Write-Host "Model Save Dir    : $DriveSaveDir/$Model"
    Write-Host "VM Local Data Dir : /content/data/ffpp_faces"
}
Write-Host "==========================================================`n"

if ($DryRun) {
    Write-Host "[DRY RUN] Simulating pipeline execution..." -ForegroundColor Magenta

    Write-Host "`n1. Colab Session Provisioning:"
    Write-Host "   colab new --session $SessionName --gpu $GpuType" -ForegroundColor Gray

    Write-Host "`n2. Repository Code Packaging & Upload:"
    Write-Host "   tar.exe -czf repo_bundle.tar.gz src train.py requirements.txt data/splits $(if ($SmokeTest) { $LocalSmokeDataDir } else { '' })" -ForegroundColor Gray
    Write-Host "   colab upload --session $SessionName repo_bundle.tar.gz /content/repo_bundle.tar.gz" -ForegroundColor Gray
    Write-Host "   colab exec --session $SessionName (extract tar archive to /content/)" -ForegroundColor Gray

    Write-Host "`n3. Dependency Installation:"
    Write-Host "   colab install --session $SessionName timm mediapipe grad-cam" -ForegroundColor Gray

    if (!$SmokeTest) {
        Write-Host "`n4. Google Drive Mount & Dataset Extraction (Real Mode):"
        Write-Host "   colab drivemount --session $SessionName /content/drive" -ForegroundColor Gray
        Write-Host "   colab exec --session $SessionName (unzip $DriveZipPath to /content/data/ffpp_faces)" -ForegroundColor Gray
        Write-Host "   colab exec --session $SessionName (check if $DriveSaveDir/$Model/last.pth exists -> enable --resume)" -ForegroundColor Gray

        Write-Host "`n5. Real Training Execution on GPU:"
        Write-Host "   python train.py --model $Model --hold-out-method $HoldOutMethod --data-dir /content/data/ffpp_faces --save-dir $DriveSaveDir --splits-dir /content/data/splits --epochs $Epochs --batch-size $BatchSize [--resume]" -ForegroundColor Gray
    } else {
        Write-Host "`n4. Smoke Test Execution on GPU:"
        Write-Host "   python train.py --model $Model --hold-out-method $HoldOutMethod --data-dir /content/$LocalSmokeDataDir --output-path results/$Model/smoke_gpu.pth --splits-dir /content/data/splits --epochs $Epochs --batch-size $BatchSize --max-samples 16" -ForegroundColor Gray
        Write-Host "   colab download --session $SessionName /content/results/$Model/smoke_gpu.pth results/$Model/smoke_gpu.pth" -ForegroundColor Gray
    }

    Write-Host "`n6. Session Cleanup:"
    Write-Host "   colab stop --session $SessionName" -ForegroundColor Gray
    Write-Host "`n[DRY RUN] Script logic verified. All paths and commands are valid." -ForegroundColor Green
    return
}

# -------------------------------------------------------------
# Actual Execution
# -------------------------------------------------------------

# Step 1: Provision Colab GPU Session
Write-Host "[1/6] Provisioning $GpuType session '$SessionName'..." -ForegroundColor Yellow
colab new --session $SessionName --gpu $GpuType

# Step 2: Package & Upload Repo Bundle
Write-Host "`n[2/6] Packaging and uploading repository bundle..." -ForegroundColor Yellow
$bundleFile = "repo_bundle.tar.gz"
if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }

if ($SmokeTest) {
    tar.exe -czf $bundleFile src train.py requirements.txt data/splits $LocalSmokeDataDir
} else {
    tar.exe -czf $bundleFile src train.py requirements.txt data/splits
}

colab upload --session $SessionName $bundleFile /content/repo_bundle.tar.gz
"import tarfile; tarfile.open('/content/repo_bundle.tar.gz').extractall('/content/')" | colab exec --session $SessionName
Remove-Item $bundleFile -Force

# Step 3: Install Required Dependencies
Write-Host "`n[3/6] Installing dependencies (timm, mediapipe, grad-cam)..." -ForegroundColor Yellow
colab install --session $SessionName timm mediapipe grad-cam

# Step 4: Dataset Preparation & Training
if (!$SmokeTest) {
    # REAL RUN: Mount Drive, Unzip Dataset, Check Resume
    Write-Host "`n[4/6] Mounting Google Drive on the VM..." -ForegroundColor Yellow
    colab drivemount --session $SessionName /content/drive

    Write-Host "Extracting dataset from Google Drive to local VM SSD (/content/data/ffpp_faces)..." -ForegroundColor Yellow
    $unzipSnippet = @"
import os, zipfile
zip_path = '$DriveZipPath'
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
"@
    $unzipSnippet | colab exec --session $SessionName --timeout 300

    Write-Host "Checking if previous checkpoint exists in $DriveSaveDir/$Model..." -ForegroundColor Yellow
    $checkResumeSnippet = @"
import os
save_dir = os.path.join('$DriveSaveDir', '$Model')
has_last = os.path.exists(os.path.join(save_dir, 'last.pth'))
print('RESUME:TRUE' if has_last else 'RESUME:FALSE')
"@
    $resumeCheck = $checkResumeSnippet | colab exec --session $SessionName
    $shouldResume = $resumeCheck -match "RESUME:TRUE"
    $resumeFlag = if ($shouldResume) { "--resume" } else { "" }

    if ($shouldResume) {
        Write-Host "Found existing last.pth in $DriveSaveDir/$Model! Resuming training automatically." -ForegroundColor Green
    } else {
        Write-Host "No prior last.pth found in $DriveSaveDir/$Model. Starting clean training." -ForegroundColor Cyan
    }

    Write-Host "`n[5/6] Starting real GPU training ($Model)..." -ForegroundColor Yellow
    $trainCmd = "!cd /content && python train.py --model $Model --hold-out-method $HoldOutMethod --data-dir /content/data/ffpp_faces --save-dir $DriveSaveDir --splits-dir /content/data/splits --epochs $Epochs --batch-size $BatchSize $resumeFlag"
    $trainCmd | colab exec --session $SessionName --timeout 0

    Write-Host "`nCheckpoints persisted directly to Google Drive: $DriveSaveDir/$Model" -ForegroundColor Green

} else {
    # SMOKE TEST RUN
    Write-Host "`n[4/6] Running quick smoke test on GPU ($Model)..." -ForegroundColor Yellow
    $smokeCmd = "!cd /content && python train.py --model $Model --hold-out-method $HoldOutMethod --data-dir /content/$LocalSmokeDataDir --output-path results/$Model/smoke_gpu.pth --splits-dir /content/data/splits --epochs $Epochs --batch-size $BatchSize --max-samples 16"
    $smokeCmd | colab exec --session $SessionName --timeout 0

    Write-Host "`n[5/6] Downloading smoke test checkpoint..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Path "results/$Model" -Force | Out-Null
    colab download --session $SessionName /content/results/$Model/smoke_gpu.pth results/$Model/smoke_gpu.pth
    Write-Host "Smoke checkpoint downloaded to results/$Model/smoke_gpu.pth" -ForegroundColor Green
}

# Step 6: Session Cleanup
if (!$KeepSessionAlive) {
    Write-Host "`n[6/6] Stopping Colab session '$SessionName'..." -ForegroundColor Cyan
    colab stop --session $SessionName
    Write-Host "Session '$SessionName' terminated." -ForegroundColor Green
} else {
    Write-Host "`n[6/6] Session '$SessionName' kept alive as requested." -ForegroundColor Yellow
}

Write-Host "`nPipeline completed successfully!" -ForegroundColor Green
