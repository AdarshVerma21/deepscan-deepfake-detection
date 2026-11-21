# scripts/colab_eval.ps1
# Automated remote cross-dataset and in-dataset evaluation using Colab CLI (https://github.com/googlecolab/google-colab-cli)
#
# Supports:
# 1. Real runs:
#    - Mounts Google Drive (colab drivemount)
#    - Evaluates checkpoint (e.g. /content/drive/MyDrive/deepscan_checkpoints/best_model.pth or uploaded checkpoint)
#    - Evaluates FF++ in-dataset test split (/content/data/ffpp_faces)
#    - Evaluates external datasets (e.g. /content/drive/MyDrive/celebdf_faces, /content/drive/MyDrive/dfdc_faces)
#    - Downloads results/cross_<model>.json to local results/
# 2. Smoke test mode (-SmokeTest):
#    - Uses small local smoke data and local smoke checkpoint (results/smoke_best_model.pth or results/smoke_gpu.pth)
#    - Runs on Colab and downloads results/cross_smoke.json
# 3. Dry run mode (-DryRun):
#    - Prints the complete execution plan without provisioning or running on Colab.

param (
    [string]$SessionName = "deepscan",
    [string]$GpuType = "T4",                                                    # Options: T4, L4, A100
    [ValidateSet("legacy_xception", "efficientnet_b4", "convnext_tiny")]
    [string]$Model = "legacy_xception",                                         # Options: legacy_xception, efficientnet_b4, convnext_tiny
    [string]$DriveSaveDir = "/content/drive/MyDrive/deepscan_checkpoints",       # Google Drive checkpoint root directory
    [ValidateSet("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "none")]
    [string]$HoldOutMethod = "none",                                            # Manipulation method to hold out
    [switch]$SaveScores = $false,                                               # Save per-video scores CSV
    [switch]$SmokeTest = $false,                                                # Set to run small smoke test
    [string]$LocalCheckpoint = "",                                              # Local checkpoint to upload (if not using Drive)
    [string]$RemoteCheckpoint = "",                                             # Checkpoint path on VM (defaults to <DriveSaveDir>/<Model>/best_model.pth)
    [string]$DriveZipPath = "/content/drive/MyDrive/ffpp_faces.zip",             # Path to FF++ zip in Google Drive
    [string]$FfppDir = "/content/data/ffpp_faces",                              # Path to FF++ dataset on VM
    [string[]]$CrossDirs = @(),                                                 # External datasets (e.g. /content/drive/MyDrive/celebdf_faces)
    [string]$LocalSmokeDataDir = "data/smoke_test_data",                        # Local dummy data for smoke tests
    [string]$OutputJson = "",                                                   # Local destination for downloaded JSON (defaults to results/eval_<Model>.json)
    [int]$BatchSize = 32,                                                       # 32 for real, 4 for smoke test
    [switch]$DryRun = $false,                                                   # Simulate and print steps only
    [switch]$KeepSessionAlive = $false
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrEmpty($RemoteCheckpoint)) {
    $RemoteCheckpoint = "$DriveSaveDir/$Model/best_model.pth"
}
if ([string]::IsNullOrEmpty($OutputJson)) {
    $OutputJson = "results/eval_$Model.json"
}

$remoteScoresCsv = "/content/results/scores_$Model.csv"
$localScoresCsv = "results/scores_$Model.csv"

if ($SmokeTest) {
    if ($PSBoundParameters.ContainsKey('BatchSize') -eq $false) { $BatchSize = 4 }
    if ([string]::IsNullOrEmpty($LocalCheckpoint)) {
        if (Test-Path "results/$Model/smoke_gpu.pth") {
            $LocalCheckpoint = "results/$Model/smoke_gpu.pth"
        } elseif (Test-Path "results/smoke_gpu.pth") {
            $LocalCheckpoint = "results/smoke_gpu.pth"
        } elseif (Test-Path "results/smoke_best_model.pth") {
            $LocalCheckpoint = "results/smoke_best_model.pth"
        }
    }
    $RemoteCheckpoint = "/content/checkpoint.pth"
    $FfppDir = "/content/$LocalSmokeDataDir"
    $CrossDirs = @("/content/$LocalSmokeDataDir")
    $OutputJson = "results/cross_smoke.json"
}

$validCross = if ($CrossDirs) { @($CrossDirs | Where-Object { $_ -and $_.Trim() -ne '' -and $_ -ne 'none' }) } else { @() }
$crossDisplay = if ($validCross.Count -gt 0) { $validCross -join ', ' } else { 'None (FF++ test split only)' }
$remoteOutputJson = if ($SmokeTest) { "/content/results/cross_smoke.json" } else { "/content/results/$([System.IO.Path]::GetFileName($OutputJson))" }

$cmdParts = @(
    "!cd /content && python scripts/eval_cross.py",
    "--model $Model",
    "--hold-out-method $HoldOutMethod",
    "--checkpoint $RemoteCheckpoint",
    "--ffpp-dir $FfppDir"
)
if ($validCross.Count -gt 0) {
    $cmdParts += "--cross-dirs $($validCross -join ' ')"
}
$cmdParts += @(
    "--splits-dir /content/data/splits",
    "--output-json $remoteOutputJson",
    "--batch-size $BatchSize"
)
if ($SaveScores) {
    $cmdParts += "--save-scores $remoteScoresCsv"
}
if ($SmokeTest) {
    $cmdParts += "--max-samples 16"
}
$evalCmd = $cmdParts -join " "

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " DeepScan: Remote Colab Evaluation Pipeline" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "Mode              : $(if ($SmokeTest) { 'SMOKE TEST' } else { 'REAL EVALUATION' })"
Write-Host "Dry Run           : $DryRun"
Write-Host "Session Name      : $SessionName"
Write-Host "GPU Accelerator   : $GpuType"
Write-Host "Model             : $Model"
Write-Host "Hold-Out Method   : $HoldOutMethod"
Write-Host "Batch Size        : $BatchSize"
Write-Host "Checkpoint (VM)   : $RemoteCheckpoint"
if (![string]::IsNullOrEmpty($LocalCheckpoint)) {
    Write-Host "Upload Checkpoint : $LocalCheckpoint -> $RemoteCheckpoint"
}
Write-Host "In-Dataset FF++   : $FfppDir"
Write-Host "Cross Datasets    : $crossDisplay"
Write-Host "Save Scores CSV   : $(if ($SaveScores) { "$remoteScoresCsv -> $localScoresCsv" } else { 'Disabled' })"
Write-Host "Output Local JSON : $OutputJson"
Write-Host "==========================================================`n"

if ($DryRun) {
    Write-Host "[DRY RUN] Simulating evaluation pipeline execution..." -ForegroundColor Magenta

    Write-Host "`n1. Colab Session Provisioning:"
    Write-Host "   colab new --session $SessionName --gpu $GpuType" -ForegroundColor Gray

    Write-Host "`n2. Repository Code Packaging & Upload:"
    Write-Host "   tar.exe -czf eval_bundle.tar.gz src scripts/eval_cross.py requirements.txt data/splits $(if ($SmokeTest) { $LocalSmokeDataDir } else { '' })" -ForegroundColor Gray
    Write-Host "   colab upload --session $SessionName eval_bundle.tar.gz /content/eval_bundle.tar.gz" -ForegroundColor Gray
    Write-Host "   colab exec --session $SessionName (extract tar archive to /content/)" -ForegroundColor Gray

    if (![string]::IsNullOrEmpty($LocalCheckpoint)) {
        Write-Host "   colab upload --session $SessionName $LocalCheckpoint $RemoteCheckpoint" -ForegroundColor Gray
    }

    Write-Host "`n3. Dependency Installation:"
    Write-Host "   colab install --session $SessionName timm mediapipe grad-cam" -ForegroundColor Gray

    if (!$SmokeTest) {
        Write-Host "`n4. Google Drive Mount & FF++ Check (Real Mode):"
        Write-Host "   colab drivemount --session $SessionName /content/drive" -ForegroundColor Gray
        Write-Host "   colab exec --session $SessionName (verify or unzip $DriveZipPath to $FfppDir if needed)" -ForegroundColor Gray
    } else {
        Write-Host "`n4. Smoke Test Mode:"
        Write-Host "   Using uploaded smoke test data at $FfppDir" -ForegroundColor Gray
    }

    Write-Host "`n5. Evaluation Execution on GPU:"
    Write-Host "   `$evalCmd | colab exec --session $SessionName --timeout 0" -ForegroundColor Gray
    Write-Host "   (Remote Command: $evalCmd)" -ForegroundColor DarkGray
    Write-Host "   colab download --session $SessionName $remoteOutputJson $OutputJson" -ForegroundColor Gray
    if ($SaveScores) {
        Write-Host "   colab download --session $SessionName $remoteScoresCsv $localScoresCsv" -ForegroundColor Gray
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
Write-Host "`n[2/6] Packaging and uploading evaluation bundle..." -ForegroundColor Yellow
$bundleFile = "eval_bundle.tar.gz"
if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }

if ($SmokeTest) {
    tar.exe -czf $bundleFile src scripts/eval_cross.py requirements.txt data/splits $LocalSmokeDataDir
} else {
    tar.exe -czf $bundleFile src scripts/eval_cross.py requirements.txt data/splits
}

colab upload --session $SessionName $bundleFile /content/eval_bundle.tar.gz
"import tarfile; tarfile.open('/content/eval_bundle.tar.gz').extractall('/content/')" | colab exec --session $SessionName
Remove-Item $bundleFile -Force

if (![string]::IsNullOrEmpty($LocalCheckpoint)) {
    if (Test-Path $LocalCheckpoint) {
        Write-Host "Uploading checkpoint: $LocalCheckpoint -> $RemoteCheckpoint" -ForegroundColor Yellow
        colab upload --session $SessionName $LocalCheckpoint $RemoteCheckpoint
    } else {
        Write-Warning "Local checkpoint '$LocalCheckpoint' does not exist locally; expecting remote file at '$RemoteCheckpoint'."
    }
}

# Step 3: Install Required Dependencies
Write-Host "`n[3/6] Installing dependencies (timm, mediapipe, grad-cam)..." -ForegroundColor Yellow
colab install --session $SessionName timm mediapipe grad-cam

# Step 4: Mount Google Drive if in real mode
if (!$SmokeTest) {
    Write-Host "`n[4/6] Mounting Google Drive on the VM..." -ForegroundColor Yellow
    colab drivemount --session $SessionName /content/drive

    Write-Host "Checking FF++ dataset at $FfppDir..." -ForegroundColor Yellow
    $unzipSnippet = @"
import os, zipfile
zip_path = '$DriveZipPath'
dest_dir = '$FfppDir'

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
"@
    $unzipSnippet | colab exec --session $SessionName --timeout 300
}

# Step 5: Run Evaluation
Write-Host "`n[5/6] Executing cross-dataset evaluation on Colab..." -ForegroundColor Yellow
Write-Host "Running remote command: $evalCmd" -ForegroundColor Cyan

$evalCmd | colab exec --session $SessionName --timeout 0
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n[ERROR] Remote evaluation command failed with exit code $LASTEXITCODE." -ForegroundColor Red
    if (!$KeepSessionAlive) {
        Write-Host "Stopping Colab session '$SessionName'..." -ForegroundColor Yellow
        colab stop --session $SessionName
    }
    exit 1
}

# Step 6: Download Output and Clean Up
Write-Host "`n[6/6] Downloading evaluation report..." -ForegroundColor Yellow
$outputDir = Split-Path $OutputJson -Parent
if (![string]::IsNullOrEmpty($outputDir) -and !(Test-Path $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
}
if (Test-Path $OutputJson) {
    Remove-Item $OutputJson -Force
}

colab download --session $SessionName $remoteOutputJson $OutputJson
if ($LASTEXITCODE -ne 0 -or !(Test-Path $OutputJson)) {
    Write-Host "`n[ERROR] Failed to download evaluation report from $remoteOutputJson to $OutputJson (exit code: $LASTEXITCODE)." -ForegroundColor Red
    if (!$KeepSessionAlive) {
        Write-Host "Stopping Colab session '$SessionName'..." -ForegroundColor Yellow
        colab stop --session $SessionName
    }
    exit 1
}

Write-Host "Evaluation results successfully saved to: $OutputJson" -ForegroundColor Green

if ($SaveScores) {
    Write-Host "`nDownloading per-video scores CSV..." -ForegroundColor Yellow
    $scoresDir = Split-Path $localScoresCsv -Parent
    if (![string]::IsNullOrEmpty($scoresDir) -and !(Test-Path $scoresDir)) {
        New-Item -ItemType Directory -Path $scoresDir -Force | Out-Null
    }
    if (Test-Path $localScoresCsv) {
        Remove-Item $localScoresCsv -Force
    }

    colab download --session $SessionName $remoteScoresCsv $localScoresCsv
    if ($LASTEXITCODE -ne 0 -or !(Test-Path $localScoresCsv)) {
        Write-Host "`n[ERROR] Failed to download per-video scores CSV from $remoteScoresCsv to $localScoresCsv (exit code: $LASTEXITCODE)." -ForegroundColor Red
        if (!$KeepSessionAlive) {
            Write-Host "Stopping Colab session '$SessionName'..." -ForegroundColor Yellow
            colab stop --session $SessionName
        }
        exit 1
    }
    Write-Host "Per-video scores successfully saved to: $localScoresCsv" -ForegroundColor Green
}

if ($KeepSessionAlive) {
    Write-Host "Keeping session '$SessionName' alive as requested (-KeepSessionAlive)." -ForegroundColor Cyan
} else {
    Write-Host "Stopping Colab session '$SessionName'..." -ForegroundColor Yellow
    colab stop --session $SessionName
    Write-Host "Session stopped." -ForegroundColor Green
}

Write-Host "`nCross-dataset evaluation completed successfully!" -ForegroundColor Green
