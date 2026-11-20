# scripts/colab_train.ps1
# Automated remote training pipeline using the Colab CLI (https://github.com/googlecolab/google-colab-cli)

param (
    [string]$SessionName = "deepscan",
    [string]$GpuType = "T4",                           # Options: T4, L4, A100 (depending on Colab tier)
    [string]$LocalDataDir = "data/smoke_test_data",    # Change to data/ffpp_faces for full training
    [string]$SaveDir = "results",                      # Can be a Google Drive path, e.g. /content/drive/MyDrive/deepscan
    [int]$Epochs = 2,                                  # Change to 8 for full training
    [int]$BatchSize = 4,                               # Change to 32 for full training
    [switch]$Resume = $false,                          # Resume from last.pth in SaveDir
    [switch]$KeepSessionAlive = $false
)

$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " DeepScan: Remote Colab Training Pipeline" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "Session Name      : $SessionName"
Write-Host "GPU Accelerator   : $GpuType"
Write-Host "Local Data Path   : $LocalDataDir"
Write-Host "Save Directory    : $SaveDir"
Write-Host "Epochs            : $Epochs"
Write-Host "Batch Size        : $BatchSize"
Write-Host "Resume            : $Resume"
Write-Host ""

# Step 1: Provision Colab GPU Session
Write-Host "[1/6] Provisioning $GpuType session '$SessionName'..." -ForegroundColor Yellow
try {
    colab new --session $SessionName --gpu $GpuType
} catch {
    Write-Warning "Failed to allocate new session directly. Checking existing sessions..."
    colab sessions
    throw $_
}

# Step 2: Bundle repository files and dataset
Write-Host "`n[2/6] Packaging repository files and data into repo_bundle.tar.gz..." -ForegroundColor Yellow
$bundleFile = "repo_bundle.tar.gz"
if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }

tar.exe -czf $bundleFile src train.py requirements.txt $LocalDataDir
Write-Host "Bundle created: $((Get-Item $bundleFile).Length / 1MB | ForEach-Object { '{0:N2} MB' -f $_ })"

# Step 3: Upload bundle to Colab VM
Write-Host "`n[3/6] Uploading bundle to Colab VM..." -ForegroundColor Yellow
colab upload --session $SessionName $bundleFile /content/repo_bundle.tar.gz

# Step 4: Extract bundle on remote machine
Write-Host "`n[4/6] Extracting files on remote VM..." -ForegroundColor Yellow
"import tarfile; tarfile.open('/content/repo_bundle.tar.gz').extractall('/content/')" | colab exec --session $SessionName

# Step 5: Install required dependencies on remote machine (skips torch/torchvision already present)
Write-Host "`n[5/6] Installing dependencies (timm, mediapipe, grad-cam)..." -ForegroundColor Yellow
colab install --session $SessionName timm mediapipe grad-cam

# Step 6: Run training on GPU
Write-Host "`n[6/6] Executing train.py on GPU accelerator..." -ForegroundColor Yellow
$remoteDataPath = "/content/$($LocalDataDir.Replace('\', '/'))"
$remoteSaveDir = if ($SaveDir.StartsWith("/")) { $SaveDir } else { "/content/$($SaveDir.Replace('\', '/'))" }

$resumeFlag = if ($Resume) { "--resume" } else { "" }
$trainCmd = "!cd /content && python train.py --data-dir $remoteDataPath --save-dir $remoteSaveDir --epochs $Epochs --batch-size $BatchSize $resumeFlag"
$trainCmd | colab exec --session $SessionName --timeout 0

# Step 7: Download trained checkpoints
Write-Host "`n[7/7] Downloading trained checkpoint from Colab VM..." -ForegroundColor Yellow
$localSaveDir = if ($SaveDir.StartsWith("/")) { "results" } else { $SaveDir }
if (!(Test-Path $localSaveDir)) {
    New-Item -ItemType Directory -Path $localSaveDir -Force | Out-Null
}

try {
    colab download --session $SessionName "$remoteSaveDir/best_model.pth" "$localSaveDir/best_model_gpu.pth"
    colab download --session $SessionName "$remoteSaveDir/last.pth" "$localSaveDir/last_gpu.pth"
    Write-Host "Checkpoints successfully downloaded to $localSaveDir" -ForegroundColor Green
} catch {
    Write-Warning "Direct download skipped (e.g. if saved directly to mounted Google Drive): $_"
}

# Cleanup
if (!$KeepSessionAlive) {
    Write-Host "`nStopping Colab session '$SessionName'..." -ForegroundColor Cyan
    colab stop --session $SessionName
    Write-Host "Session '$SessionName' stopped." -ForegroundColor Green
} else {
    Write-Host "`nSession '$SessionName' kept alive as requested." -ForegroundColor Yellow
}

if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }
Write-Host "`nPipeline completed successfully!" -ForegroundColor Green
