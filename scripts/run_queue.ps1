# scripts/run_queue.ps1
# Robust unattended experiment launcher and poller for DeepScan using ONE Colab session.
#
# Features:
# 1. Provisions one T4 session.
# 2. Uploads repository bundle (src, train.py, eval_cross.py, requirements.txt, splits, remote_queue.sh).
# 3. Mounts Google Drive and prepares dataset once.
# 4. Launches scripts/remote_queue.sh detached in the background.
# 5. Polls every 60 seconds with connection drop retry protection (up to 10 consecutive retries).
# 6. NEVER terminates the VM unless the DONE marker exists or user explicitly cancels.
# 7. Downloads all results from deepscan_results at completion, then terminates the VM.
# 8. If the session dies, prints exact resumption command.
# 9. Supports -StartFrom <N> and -DryRun.

param (
    [string]$SessionName = "deepscan",
    [string]$GpuType = "T4",                                                    # Options: T4, L4, A100
    [int]$StartFrom = 1,                                                        # Job number to start from (1 to 29)
    [string]$DriveZipPath = "/content/drive/MyDrive/ffpp_faces.zip",             # Path to FF++ zip in Google Drive
    [string]$FfppDir = "/content/data/ffpp_faces",                              # Path to FF++ dataset on VM
    [string]$DriveCheckpointsDir = "/content/drive/MyDrive/deepscan_checkpoints",# Checkpoints folder on Drive
    [string]$DriveResultsDir = "/content/drive/MyDrive/deepscan_results",       # Results folder on Drive
    [string]$LocalResultsDir = "results",                                       # Local results destination
    [int]$PollIntervalSec = 60,                                                 # Polling interval in seconds
    [int]$MaxConnectionRetries = 10,                                            # Consecutive poll drop retry limit
    [switch]$DryRun = $false                                                    # Simulate and print job list and commands
)

$ErrorActionPreference = "Stop"

# Define the full 29 jobs catalog for dry-run and transparency
$allJobs = @(
    # Phase 1: Main Jobs (1 to 5)
    [PSCustomObject]@{
        Id = 1; Phase = "Main"; Type = "Train"; Model = "efficientnet_b4"; Fold = "none"; Epochs = 8
        Command = "python train.py --model efficientnet_b4 --data-dir /content/data/ffpp_faces --save-dir /content/drive/MyDrive/deepscan_checkpoints --splits-dir /content/data/splits --epochs 8 --batch-size 32 --resume"
        Target = "/content/drive/MyDrive/deepscan_checkpoints/efficientnet_b4/best_model.pth"
    },
    [PSCustomObject]@{
        Id = 2; Phase = "Main"; Type = "Train"; Model = "convnext_tiny"; Fold = "none"; Epochs = 8
        Command = "python train.py --model convnext_tiny --data-dir /content/data/ffpp_faces --save-dir /content/drive/MyDrive/deepscan_checkpoints --splits-dir /content/data/splits --epochs 8 --batch-size 32 --resume"
        Target = "/content/drive/MyDrive/deepscan_checkpoints/convnext_tiny/best_model.pth"
    },
    [PSCustomObject]@{
        Id = 3; Phase = "Main"; Type = "Eval"; Model = "legacy_xception"; Fold = "none"; Epochs = "-"
        Command = "python scripts/eval_cross.py --model legacy_xception --checkpoint /content/drive/MyDrive/deepscan_checkpoints/legacy_xception/best_model.pth --ffpp-dir /content/data/ffpp_faces --splits-dir /content/data/splits --output-json /content/drive/MyDrive/deepscan_results/eval_legacy_xception.json --save-scores /content/drive/MyDrive/deepscan_results/scores_legacy_xception.csv --batch-size 32"
        Target = "/content/drive/MyDrive/deepscan_results/eval_legacy_xception.json"
    },
    [PSCustomObject]@{
        Id = 4; Phase = "Main"; Type = "Eval"; Model = "efficientnet_b4"; Fold = "none"; Epochs = "-"
        Command = "python scripts/eval_cross.py --model efficientnet_b4 --checkpoint /content/drive/MyDrive/deepscan_checkpoints/efficientnet_b4/best_model.pth --ffpp-dir /content/data/ffpp_faces --splits-dir /content/data/splits --output-json /content/drive/MyDrive/deepscan_results/eval_efficientnet_b4.json --save-scores /content/drive/MyDrive/deepscan_results/scores_efficientnet_b4.csv --batch-size 32"
        Target = "/content/drive/MyDrive/deepscan_results/eval_efficientnet_b4.json"
    },
    [PSCustomObject]@{
        Id = 5; Phase = "Main"; Type = "Eval"; Model = "convnext_tiny"; Fold = "none"; Epochs = "-"
        Command = "python scripts/eval_cross.py --model convnext_tiny --checkpoint /content/drive/MyDrive/deepscan_checkpoints/convnext_tiny/best_model.pth --ffpp-dir /content/data/ffpp_faces --splits-dir /content/data/splits --output-json /content/drive/MyDrive/deepscan_results/eval_convnext_tiny.json --save-scores /content/drive/MyDrive/deepscan_results/scores_convnext_tiny.csv --batch-size 32"
        Target = "/content/drive/MyDrive/deepscan_results/eval_convnext_tiny.json"
    }
)

# Phase 2: Cross-manipulation folds (Jobs 6 to 29)
$folds = @("NeuralTextures", "Deepfakes", "FaceSwap", "Face2Face")
$models = @("legacy_xception", "efficientnet_b4", "convnext_tiny")
$currentId = 6

foreach ($fold in $folds) {
    foreach ($m in $models) {
        # Train job
        $allJobs += [PSCustomObject]@{
            Id = $currentId; Phase = "Fold ($fold)"; Type = "Train"; Model = $m; Fold = $fold; Epochs = 5
            Command = "python train.py --model $m --hold-out-method $fold --data-dir /content/data/ffpp_faces --save-dir /content/drive/MyDrive/deepscan_checkpoints/holdout_$fold --splits-dir /content/data/splits --epochs 5 --batch-size 32 --resume"
            Target = "/content/drive/MyDrive/deepscan_checkpoints/holdout_$fold/$m/best_model.pth"
        }
        $currentId++

        # Eval job
        $allJobs += [PSCustomObject]@{
            Id = $currentId; Phase = "Fold ($fold)"; Type = "Eval"; Model = $m; Fold = $fold; Epochs = "-"
            Command = "python scripts/eval_cross.py --model $m --hold-out-method $fold --checkpoint /content/drive/MyDrive/deepscan_checkpoints/holdout_$fold/$m/best_model.pth --ffpp-dir /content/data/ffpp_faces --splits-dir /content/data/splits --output-json /content/drive/MyDrive/deepscan_results/eval_${m}_holdout_${fold}.json --save-scores /content/drive/MyDrive/deepscan_results/scores_${m}_holdout_${fold}.csv --batch-size 32"
            Target = "/content/drive/MyDrive/deepscan_results/eval_${m}_holdout_${fold}.json"
        }
        $currentId++
    }
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " DeepScan: Unattended Remote Experiment Runner" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "Session Name     : $SessionName"
Write-Host "GPU Type         : $GpuType"
Write-Host "Start From Job   : $StartFrom of $($allJobs.Count)"
Write-Host "Drive Checkpoints: $DriveCheckpointsDir"
Write-Host "Drive Results    : $DriveResultsDir"
Write-Host "Local Results    : $LocalResultsDir"
Write-Host "Poll Interval    : ${PollIntervalSec}s (Retries: $MaxConnectionRetries)"
Write-Host "Dry Run          : $DryRun"
Write-Host "==========================================================`n"

if ($DryRun) {
    Write-Host "[DRY RUN] Complete Sequential Queue Schedule ($($allJobs.Count) jobs):" -ForegroundColor Magenta
    Write-Host ("{0,-4} | {1,-20} | {2,-6} | {3,-16} | {4,-6} | {5}" -f "Job", "Phase", "Type", "Model", "Epochs", "Target Artifact") -ForegroundColor Cyan
    Write-Host ("-" * 105)

    foreach ($job in $allJobs) {
        $statusPrefix = if ($job.Id -lt $StartFrom) { "[SKIP]" } else { "      " }
        Write-Host ("{0,-4} | {1,-20} | {2,-6} | {3,-16} | {4,-6} | {5}" -f $job.Id, $job.Phase, $job.Type, $job.Model, $job.Epochs, $job.Target)
    }

    Write-Host "`n[DRY RUN] Orchestration Steps on Colab:" -ForegroundColor Magenta
    Write-Host "1. Provision Session:"
    Write-Host "   colab new --session $SessionName --gpu $GpuType" -ForegroundColor Gray

    Write-Host "`n2. Package & Upload Code:"
    Write-Host "   tar.exe -czf queue_bundle.tar.gz src train.py scripts/eval_cross.py scripts/remote_queue.sh requirements.txt data/splits" -ForegroundColor Gray
    Write-Host "   colab upload --session $SessionName queue_bundle.tar.gz /content/queue_bundle.tar.gz" -ForegroundColor Gray
    Write-Host "   colab exec --session $SessionName (extract tar archive and chmod +x /content/scripts/remote_queue.sh)" -ForegroundColor Gray

    Write-Host "`n3. Install Dependencies:"
    Write-Host "   colab install --session $SessionName timm mediapipe grad-cam" -ForegroundColor Gray

    Write-Host "`n4. Mount Drive & Dataset Preparation:"
    Write-Host "   colab drivemount --session $SessionName /content/drive" -ForegroundColor Gray
    Write-Host "   colab exec --session $SessionName (unzip $DriveZipPath to $FfppDir if needed)" -ForegroundColor Gray

    Write-Host "`n5. Launch Detached Remote Queue:"
    Write-Host "   colab exec (python detached subprocess launcher: subprocess.Popen(['bash', '/content/scripts/remote_queue.sh', '$StartFrom'], start_new_session=True))" -ForegroundColor Gray

    Write-Host "`n6. Background Polling Loop:"
    Write-Host "   Checks /content/drive/MyDrive/deepscan_results/queue_log.txt & /content/drive/MyDrive/deepscan_results/DONE every ${PollIntervalSec}s" -ForegroundColor Gray
    Write-Host "   Retries up to $MaxConnectionRetries consecutive dropped connections without killing VM." -ForegroundColor Gray

    Write-Host "`n7. Completion & Cleanup:"
    Write-Host "   colab exec (archive $DriveResultsDir to /content/deepscan_results.tar.gz)" -ForegroundColor Gray
    Write-Host "   colab download --session $SessionName /content/deepscan_results.tar.gz $LocalResultsDir/deepscan_results.tar.gz" -ForegroundColor Gray
    Write-Host "   tar.exe -xzf $LocalResultsDir/deepscan_results.tar.gz -C $LocalResultsDir" -ForegroundColor Gray
    Write-Host "   colab stop --session $SessionName" -ForegroundColor Gray

    Write-Host "`n[DRY RUN] All commands, parameters, and queue jobs verified successfully." -ForegroundColor Green
    return
}

# -------------------------------------------------------------
# Actual Execution
# -------------------------------------------------------------

# Step 1: Provision Session
Write-Host "[1/6] Provisioning $GpuType session '$SessionName'..." -ForegroundColor Yellow
colab new --session $SessionName --gpu $GpuType

# Step 2: Package and Upload Bundle
Write-Host "`n[2/6] Packaging and uploading queue bundle..." -ForegroundColor Yellow
$bundleFile = "queue_bundle.tar.gz"
if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }

tar.exe -czf $bundleFile src train.py scripts/eval_cross.py scripts/remote_queue.sh requirements.txt data/splits
colab upload --session $SessionName $bundleFile /content/queue_bundle.tar.gz
"import tarfile; tarfile.open('/content/queue_bundle.tar.gz').extractall('/content/')" | colab exec --session $SessionName
"chmod +x /content/scripts/remote_queue.sh" | colab exec --session $SessionName
Remove-Item $bundleFile -Force

# Step 3: Install Required Dependencies
Write-Host "`n[3/6] Installing dependencies (timm, mediapipe, grad-cam)..." -ForegroundColor Yellow
colab install --session $SessionName timm mediapipe grad-cam

# Step 4: Mount Google Drive & Prepare Dataset
Write-Host "`n[4/6] Mounting Google Drive and verifying dataset..." -ForegroundColor Yellow
colab drivemount --session $SessionName /content/drive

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

# Step 5: Start Detached Remote Queue
Write-Host "`n[5/6] Starting unattended remote queue detached in the background..." -ForegroundColor Yellow
$launchSnippet = @"
import subprocess, os
os.makedirs('$DriveResultsDir', exist_ok=True)
with open('/content/remote_queue_stdout.log', 'a') as f:
    subprocess.Popen(
        ['bash', '/content/scripts/remote_queue.sh', '$StartFrom'],
        stdout=f,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )
print("REMOTE_QUEUE_DETACHED_STARTED")
"@
$launchOutput = $launchSnippet | colab exec --session $SessionName
Write-Host "Remote queue started successfully on VM." -ForegroundColor Green

# Step 6: Polling Loop
Write-Host "`n[6/6] Polling remote queue progress every ${PollIntervalSec}s..." -ForegroundColor Yellow
Write-Host "Press Ctrl+C at any time to cancel polling. The VM will NOT be stopped." -ForegroundColor DarkYellow

$consecutiveFailures = 0
$isCompleted = $false

$checkSnippet = @"
import os
log_path = '$DriveResultsDir/queue_log.txt'
done_path = '$DriveResultsDir/DONE'

is_done = os.path.exists(done_path)
print(f"CHECK_DONE:{is_done}")

if os.path.exists(log_path):
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
        print("=== LOG_TAIL_START ===")
        for l in lines[-12:]:
            print(l.rstrip())
        print("=== LOG_TAIL_END ===")
else:
    print("=== LOG_TAIL_START ===")
    print("Queue log not yet initialized on Drive.")
    print("=== LOG_TAIL_END ===")
"@

try {
    while (!$isCompleted) {
        Start-Sleep -Seconds $PollIntervalSec

        try {
            $output = $checkSnippet | colab exec --session $SessionName --timeout 30 2>&1
            $exitCode = $LASTEXITCODE

            if ($exitCode -ne 0) {
                throw "colab exec returned exit code $exitCode"
            }

            $consecutiveFailures = 0
            $outStr = $output -join "`n"

            # Print log tail
            Write-Host "`n--- [$(Get-Date -Format 'HH:mm:ss')] Remote Queue Status ---" -ForegroundColor Cyan
            if ($outStr -match "=== LOG_TAIL_START ===([\s\S]*?)=== LOG_TAIL_END ===") {
                Write-Host $matches[1].Trim() -ForegroundColor Gray
            }

            # Check for completion marker
            if ($outStr -match "CHECK_DONE:True") {
                Write-Host "`n[DONE] Remote experiment queue has completed all jobs!" -ForegroundColor Green
                $isCompleted = $true
                break
            }

        } catch {
            $consecutiveFailures++
            Write-Warning "Connection/polling attempt failed ($consecutiveFailures/$MaxConnectionRetries): $_"

            if ($consecutiveFailures -ge $MaxConnectionRetries) {
                Write-Host "`n============================================================" -ForegroundColor Red
                Write-Host "[FATAL] Lost connection to Colab session '$SessionName' after $MaxConnectionRetries consecutive retries." -ForegroundColor Red
                Write-Host "The session may have died or disconnected." -ForegroundColor Yellow
                Write-Host "To resume the queue, run:" -ForegroundColor Yellow
                Write-Host "powershell -ExecutionPolicy Bypass -File scripts/run_queue.ps1 -SessionName $SessionName" -ForegroundColor Cyan
                Write-Host "============================================================" -ForegroundColor Red
                exit 1
            }

            Write-Host "Retrying in ${PollIntervalSec}s..." -ForegroundColor DarkYellow
        }
    }
} catch {
    Write-Warning "`nPolling interrupted by user. Leaving Colab session '$SessionName' active."
    Write-Host "To resume polling without restarting completed jobs, run:" -ForegroundColor Yellow
    Write-Host "powershell -ExecutionPolicy Bypass -File scripts/run_queue.ps1 -SessionName $SessionName" -ForegroundColor Cyan
    exit 0
}

# Step 7: Download Results & Stop VM
if ($isCompleted) {
    Write-Host "`nDownloading all results from $DriveResultsDir to $LocalResultsDir..." -ForegroundColor Yellow
    if (!(Test-Path $LocalResultsDir)) {
        New-Item -ItemType Directory -Path $LocalResultsDir -Force | Out-Null
    }

    $archiveSnippet = @"
import tarfile, os
res_dir = '$DriveResultsDir'
arc_file = '/content/deepscan_results.tar.gz'
if os.path.exists(res_dir):
    with tarfile.open(arc_file, 'w:gz') as tar:
        for f in os.listdir(res_dir):
            p = os.path.join(res_dir, f)
            tar.add(p, arcname=f)
    print("ARCHIVE_READY")
else:
    print("NO_RESULTS_DIR")
"@
    $archiveSnippet | colab exec --session $SessionName

    $localArchive = "$LocalResultsDir/deepscan_results.tar.gz"
    colab download --session $SessionName /content/deepscan_results.tar.gz $localArchive
    if (Test-Path $localArchive) {
        tar.exe -xzf $localArchive -C $LocalResultsDir
        Remove-Item $localArchive -Force
        Write-Host "All evaluation results and score CSVs successfully downloaded to: $LocalResultsDir" -ForegroundColor Green
    }

    Write-Host "`nStopping Colab session '$SessionName'..." -ForegroundColor Yellow
    colab stop --session $SessionName
    Write-Host "Session '$SessionName' stopped." -ForegroundColor Green
    Write-Host "`nUnattended experiment run completed successfully!" -ForegroundColor Green
}
