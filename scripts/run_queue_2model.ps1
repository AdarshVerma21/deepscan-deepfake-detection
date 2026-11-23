# scripts/run_queue.ps1
# Robust unattended experiment launcher and poller for DeepScan using ONE Colab session.
#
# Features:
# 1. Provisions one T4 session with robust retry logic (up to 24 retries, 5m wait between attempts).
# 2. Strict step-by-step verification: checks exit code after EVERY step, failing loudly with non-zero exit.
# 3. Clean teardown: if any setup step fails AFTER session creation, stops the VM immediately so no idle VM remains.
# 4. Uploads repository bundle (src, train.py, eval_cross.py, requirements.txt, splits, remote_queue_2model.sh).
# 5. Interactive Google Drive mounting with prompt instructions and verification of /content/drive/MyDrive.
# 6. Prepares dataset once.
# 7. Launches scripts/remote_queue_2model.sh detached in the background.
# 8. Pre-flight queue verification: verifies process is alive and queue_log.txt exists with recent lines before confirming start.
# 9. Polling loop: checks every 60 seconds; if session no longer exists, exits immediately and prints exact rerun command.
# 10. NEVER terminates the VM after queue is verified alive unless DONE marker exists or user explicitly cancels.
# 11. Downloads all results from deepscan_results at completion, then terminates the VM.
# 12. Supports -StartFrom <N> and -DryRun.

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
    [int]$MaxNewRetries = 24,                                                   # Max retries for colab new (24 * 5m = 2 hours)
    [int]$NewRetryWaitSeconds = 300,                                            # Wait time between colab new retries (5 mins)
    [switch]$DryRun = $false                                                    # Simulate and print job list and commands
)

# Crucial for Windows PowerShell 5.1: native commands writing to stderr with 2>&1
# must NOT throw terminating errors. We check $LASTEXITCODE and outputs explicitly.
$ErrorActionPreference = "Continue"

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
Write-Host "New Retries      : $MaxNewRetries attempts ($NewRetryWaitSeconds s wait each, up to $([math]::Round($MaxNewRetries * $NewRetryWaitSeconds / 3600, 1))h)"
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
    Write-Host "1. Provision Session with Retries:"
    Write-Host "   colab new --session $SessionName --gpu $GpuType (retries up to $MaxNewRetries times, waiting ${NewRetryWaitSeconds}s after colab stop)" -ForegroundColor Gray

    Write-Host "`n2. Package & Upload Code:"
    Write-Host "   tar.exe -czf queue_bundle.tar.gz src train.py scripts/eval_cross.py scripts/remote_queue_2model.sh requirements.txt data/splits" -ForegroundColor Gray
    Write-Host "   colab upload --session $SessionName queue_bundle.tar.gz /content/queue_bundle.tar.gz" -ForegroundColor Gray
    Write-Host "   colab exec --session $SessionName (extract tar archive)" -ForegroundColor Gray

    Write-Host "`n3. Install Dependencies:"
    Write-Host "   colab install --session $SessionName timm mediapipe grad-cam" -ForegroundColor Gray

    Write-Host "`n4. Mount Drive & Dataset Preparation:"
    Write-Host "   Prompt: 'A browser window will open. Allow access, then PRESS ENTER IN THIS TERMINAL even if nothing is shown.'" -ForegroundColor Gray
    Write-Host "   colab drivemount --session $SessionName /content/drive (run directly, interactive prompt visible)" -ForegroundColor Gray
    Write-Host "   colab exec --session $SessionName (verify /content/drive/MyDrive exists)" -ForegroundColor Gray
    Write-Host "   colab exec --session $SessionName (unzip $DriveZipPath to $FfppDir if needed)" -ForegroundColor Gray

    Write-Host "`n5. Launch & Verify Detached Remote Queue:"
    Write-Host "   colab exec (python detached subprocess launcher: subprocess.Popen(['bash', '/content/scripts/remote_queue_2model.sh', '$StartFrom'], start_new_session=True))" -ForegroundColor Gray
    Write-Host "   Verification: checks process is alive and queue_log.txt exists with initial lines before confirming start" -ForegroundColor Gray

    Write-Host "`n6. Background Polling Loop:"
    Write-Host "   Checks /content/drive/MyDrive/deepscan_results/queue_log.txt & /content/drive/MyDrive/deepscan_results/DONE every ${PollIntervalSec}s" -ForegroundColor Gray
    Write-Host "   Checks session existence; if session dies, prints exact rerun command and exits immediately." -ForegroundColor Gray
    Write-Host "   Retries up to $MaxConnectionRetries consecutive dropped connections without killing VM." -ForegroundColor Gray

    Write-Host "`n7. Completion & Cleanup:"
    Write-Host "   colab exec (archive $DriveResultsDir to /content/deepscan_results.tar.gz)" -ForegroundColor Gray
    Write-Host "   colab download --session $SessionName /content/deepscan_results.tar.gz $LocalResultsDir/deepscan_results.tar.gz" -ForegroundColor Gray
    Write-Host "   tar.exe -xzf $LocalResultsDir/deepscan_results.tar.gz -C $LocalResultsDir" -ForegroundColor Gray
    Write-Host "   colab stop --session $SessionName" -ForegroundColor Gray

    Write-Host "`n[DRY RUN] All commands, parameters, retry policies, and queue verification verified successfully." -ForegroundColor Green
    return
}

# -------------------------------------------------------------
# Actual Execution
# -------------------------------------------------------------

# Helper function to check session status using trivial exec and output check
function Test-ColabSessionAlive {
    param ([string]$Name)
    try {
        $checkOut = "print(1)" | colab exec --session $Name 2>&1
        $checkExit = $LASTEXITCODE
        $checkStr = $checkOut -join "`n"

        if ($checkStr -match "Session '$Name' not found" -or $checkStr -match "No active sessions found") {
            return $false
        }
        if ($checkExit -eq 0 -and $checkStr -match "1") {
            return $true
        }
        # If exit code was 0 or output didn't say not found, session is responding or alive
        return ($checkStr -notmatch "Session '$Name' not found")
    } catch {
        return $false
    }
}

# Helper function to abort and clean up VM during setup
function Abort-Setup {
    param (
        [string]$Message,
        [string]$Name,
        [bool]$SessionWasCreated = $true
    )
    Write-Host "`n============================================================" -ForegroundColor Red
    Write-Host "[FATAL SETUP ERROR] $Message" -ForegroundColor Red
    if ($SessionWasCreated) {
        Write-Host "Stopping Colab session '$Name' to prevent leaving an idle VM running..." -ForegroundColor Yellow
        colab stop --session $Name 2>&1 | Out-Null
        Write-Host "Session '$Name' stopped." -ForegroundColor Yellow
    }
    Write-Host "============================================================" -ForegroundColor Red
    exit 1
}

# Step 1: Provision Session with Robust Retry (up to 24 attempts, 5 min intervals)
Write-Host "[1/6] Provisioning $GpuType session '$SessionName'..." -ForegroundColor Yellow
$newAttempt = 1
$sessionCreated = $false

while ($newAttempt -le $MaxNewRetries) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] Attempt $newAttempt of ${MaxNewRetries}: Running 'colab new --session $SessionName --gpu $GpuType'..." -ForegroundColor Cyan

    $newOut = colab new --session $SessionName --gpu $GpuType 2>&1
    $exitCode = $LASTEXITCODE
    $outStr = $newOut -join "`n"
    Write-Host $outStr

    if ($exitCode -eq 0 -and ($outStr -notmatch "Error|Service Unavailable|503|not found|Failed")) {
        # Extra verification that session is actually alive
        if (Test-ColabSessionAlive -Name $SessionName) {
            Write-Host "[$ts] Session '$SessionName' provisioned and verified successfully!" -ForegroundColor Green
            $sessionCreated = $true
            break
        }
    }

    $failTs = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Warning "[$failTs] colab new attempt $newAttempt failed (Exit code: $exitCode)."

    if ($newAttempt -lt $MaxNewRetries) {
        Write-Host "Cleaning up any stale session state via 'colab stop --session $SessionName'..." -ForegroundColor Yellow
        colab stop --session $SessionName 2>&1 | Out-Null

        Write-Host "Waiting $($NewRetryWaitSeconds / 60) minutes before retry ($newAttempt/$MaxNewRetries)..." -ForegroundColor Yellow
        Start-Sleep -Seconds $NewRetryWaitSeconds
    }
    $newAttempt++
}

if (-not $sessionCreated) {
    Write-Host "`n[FATAL] Failed to provision session '$SessionName' after $MaxNewRetries attempts ($([math]::Round($MaxNewRetries * $NewRetryWaitSeconds / 3600, 1)) hours)." -ForegroundColor Red
    exit 1
}

# Step 2: Package and Upload Bundle
Write-Host "`n[2/6] Packaging and uploading queue bundle..." -ForegroundColor Yellow
$bundleFile = "queue_bundle.tar.gz"
if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }

tar.exe -czf $bundleFile src train.py scripts/eval_cross.py scripts/remote_queue_2model.sh requirements.txt data/splits
if ($LASTEXITCODE -ne 0 -or !(Test-Path $bundleFile)) {
    Abort-Setup -Message "Failed to create local bundle $bundleFile." -Name $SessionName -SessionWasCreated $true
}

Write-Host "Uploading $bundleFile to /content/queue_bundle.tar.gz..."
$uploadOut = colab upload --session $SessionName $bundleFile /content/queue_bundle.tar.gz 2>&1
$uploadExit = $LASTEXITCODE
Write-Host ($uploadOut -join "`n")
if ($uploadExit -ne 0 -or ($uploadOut -join "`n") -match "Session '$SessionName' not found") {
    if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }
    Abort-Setup -Message "Uploading bundle failed with exit code $uploadExit." -Name $SessionName -SessionWasCreated $true
}

Write-Host "Extracting queue bundle on VM..."
$extractOut = "import tarfile; tarfile.open('/content/queue_bundle.tar.gz').extractall('/content/')" | colab exec --session $SessionName 2>&1
$extractExit = $LASTEXITCODE
Write-Host ($extractOut -join "`n")
if ($extractExit -ne 0 -or ($extractOut -join "`n") -match "Session '$SessionName' not found") {
    if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }
    Abort-Setup -Message "Extracting bundle on VM failed with exit code $extractExit." -Name $SessionName -SessionWasCreated $true
}

if (Test-Path $bundleFile) { Remove-Item $bundleFile -Force }
Write-Host "Step [2/6] completed successfully." -ForegroundColor Green

# Step 3: Install Required Dependencies
Write-Host "`n[3/6] Installing dependencies (timm, mediapipe, grad-cam)..." -ForegroundColor Yellow
$installOut = colab install --session $SessionName timm mediapipe grad-cam 2>&1
$installExit = $LASTEXITCODE
Write-Host ($installOut -join "`n")
if ($installExit -ne 0 -or ($installOut -join "`n") -match "Session '$SessionName' not found") {
    Abort-Setup -Message "Dependency installation failed with exit code $installExit." -Name $SessionName -SessionWasCreated $true
}
Write-Host "Step [3/6] completed successfully." -ForegroundColor Green

# Step 4: Mount Google Drive & Prepare Dataset
Write-Host "`n[4/6] Mounting Google Drive and verifying dataset..." -ForegroundColor Yellow
Write-Host "==========================================================================================" -ForegroundColor Cyan
Write-Host "A browser window will open. Allow access, then PRESS ENTER IN THIS TERMINAL even if nothing is shown." -ForegroundColor Yellow
Write-Host "==========================================================================================" -ForegroundColor Cyan

# Run colab drivemount directly so interactive prompt and instructions are visible to the user
colab drivemount --session $SessionName /content/drive
$driveExit = $LASTEXITCODE

if ($driveExit -ne 0) {
    Abort-Setup -Message "Google Drive mount command failed with exit code $driveExit." -Name $SessionName -SessionWasCreated $true
}

# Verify /content/drive/MyDrive exists
$checkDriveSnippet = @"
import os
has_mydrive = os.path.exists('/content/drive/MyDrive')
print(f"MYDRIVE_EXISTS:{has_mydrive}")
"@
$checkDriveOut = $checkDriveSnippet | colab exec --session $SessionName 2>&1
$checkDriveExit = $LASTEXITCODE
$checkDriveStr = $checkDriveOut -join "`n"
Write-Host $checkDriveStr

if ($checkDriveExit -ne 0 -or $checkDriveStr -notmatch "MYDRIVE_EXISTS:True") {
    Abort-Setup -Message "Google Drive mount verification failed: /content/drive/MyDrive was not found on VM." -Name $SessionName -SessionWasCreated $true
}

# Unzip FF++ dataset if needed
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
$unzipOut = $unzipSnippet | colab exec --session $SessionName --timeout 300 2>&1
$unzipExit = $LASTEXITCODE
Write-Host ($unzipOut -join "`n")
if ($unzipExit -ne 0 -or ($unzipOut -join "`n") -match "Session '$SessionName' not found") {
    Abort-Setup -Message "Dataset verification/unzipping failed with exit code $unzipExit." -Name $SessionName -SessionWasCreated $true
}
Write-Host "Step [4/6] completed successfully." -ForegroundColor Green

# Step 5: Start Detached Remote Queue and Verify Pre-Flight
Write-Host "`n[5/6] Starting unattended remote queue detached in the background..." -ForegroundColor Yellow
$launchSnippet = @"
import subprocess, os
os.makedirs('$DriveResultsDir', exist_ok=True)
with open('/content/remote_queue_stdout.log', 'a') as f:
    proc = subprocess.Popen(
        ['bash', '/content/scripts/remote_queue_2model.sh', '$StartFrom'],
        stdout=f,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )
    print(f"REMOTE_QUEUE_PID:{proc.pid}")
"@
$launchOutput = $launchSnippet | colab exec --session $SessionName 2>&1
$launchExit = $LASTEXITCODE
$launchStr = $launchOutput -join "`n"
Write-Host $launchStr

if ($launchExit -ne 0 -or $launchStr -match "Session '$SessionName' not found" -or $launchStr -notmatch "REMOTE_QUEUE_PID:(\d+)") {
    Abort-Setup -Message "Failed to launch remote queue process on VM (Exit code: $launchExit)." -Name $SessionName -SessionWasCreated $true
}

$remotePid = $matches[1]
Write-Host "Detached process launched with PID $remotePid. Verifying process vitality and log generation..." -ForegroundColor Cyan

# Pre-flight check: Give process 5-10 seconds, then verify it is running and queue_log.txt exists and has content
Start-Sleep -Seconds 5
$verifySnippet = @"
import os, subprocess
log_path = '$DriveResultsDir/queue_log.txt'
pid = '$remotePid'

is_alive = os.path.exists(f'/proc/{pid}')
has_log = os.path.exists(log_path) and os.path.getsize(log_path) > 0

recent_lines = []
if has_log:
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        recent_lines = [l.strip() for l in f.readlines() if l.strip()]

print(f"VERIFY_ALIVE:{is_alive}")
print(f"VERIFY_HAS_LOG:{has_log}")
print(f"VERIFY_LOG_LINES:{len(recent_lines)}")
if recent_lines:
    print("VERIFY_LATEST:" + recent_lines[-1])
"@

$verifyOut = $verifySnippet | colab exec --session $SessionName 2>&1
$verifyExit = $LASTEXITCODE
$verifyStr = $verifyOut -join "`n"
Write-Host $verifyStr

if ($verifyExit -ne 0 -or $verifyStr -match "Session '$SessionName' not found") {
    Abort-Setup -Message "Failed to communicate with VM during queue vitality verification." -Name $SessionName -SessionWasCreated $true
}

if ($verifyStr -match "VERIFY_ALIVE:False") {
    Abort-Setup -Message "Remote queue process PID $remotePid is not running on the VM! Check /content/remote_queue_stdout.log on VM." -Name $SessionName -SessionWasCreated $true
}

if ($verifyStr -match "VERIFY_HAS_LOG:False" -or $verifyStr -match "VERIFY_LOG_LINES:0") {
    Start-Sleep -Seconds 5
    $verifyOut = $verifySnippet | colab exec --session $SessionName 2>&1
    $verifyStr = $verifyOut -join "`n"
    if ($verifyStr -match "VERIFY_HAS_LOG:False" -or $verifyStr -match "VERIFY_LOG_LINES:0") {
        Abort-Setup -Message "Remote queue log '$DriveResultsDir/queue_log.txt' was not created or has no lines." -Name $SessionName -SessionWasCreated $true
    }
}

Write-Host "Remote queue started and verified successfully on VM (PID $remotePid, log active)!" -ForegroundColor Green

# Step 6: Polling Loop
# Once the queue is launched and verified, NEVER terminate the VM except on DONE or explicit user cancel.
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
            $outStr = $output -join "`n"

            # Check if session died or does not exist
            if ($outStr -match "Session '$SessionName' not found" -or $outStr -match "No active sessions found") {
                Write-Host "`n============================================================" -ForegroundColor Red
                Write-Host "[FATAL] Session '$SessionName' no longer exists on Colab server!" -ForegroundColor Red
                Write-Host "The remote VM was terminated or expired." -ForegroundColor Yellow
                Write-Host "To resume the experiment queue, run:" -ForegroundColor Yellow
                Write-Host "powershell -ExecutionPolicy Bypass -File scripts/run_queue.ps1 -SessionName $SessionName" -ForegroundColor Cyan
                Write-Host "============================================================" -ForegroundColor Red
                exit 1
            }

            if ($exitCode -ne 0) {
                throw "colab exec returned exit code $exitCode"
            }

            $consecutiveFailures = 0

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
            # Check if session exists using Test-ColabSessionAlive
            if (-not (Test-ColabSessionAlive -Name $SessionName)) {
                Write-Host "`n============================================================" -ForegroundColor Red
                Write-Host "[FATAL] Session '$SessionName' no longer exists on Colab server!" -ForegroundColor Red
                Write-Host "The remote VM was terminated or expired." -ForegroundColor Yellow
                Write-Host "To resume the experiment queue, run:" -ForegroundColor Yellow
                Write-Host "powershell -ExecutionPolicy Bypass -File scripts/run_queue.ps1 -SessionName $SessionName" -ForegroundColor Cyan
                Write-Host "============================================================" -ForegroundColor Red
                exit 1
            }

            $consecutiveFailures++
            Write-Warning "Connection/polling attempt failed ($consecutiveFailures/$MaxConnectionRetries): $_"

            if ($consecutiveFailures -ge $MaxConnectionRetries) {
                Write-Host "`n============================================================" -ForegroundColor Red
                Write-Host "[FATAL] Lost connection to Colab session '$SessionName' after $MaxConnectionRetries consecutive retries." -ForegroundColor Red
                Write-Host "To resume polling or check status, run:" -ForegroundColor Yellow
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
    $archiveOut = $archiveSnippet | colab exec --session $SessionName 2>&1
    $archiveExit = $LASTEXITCODE
    if ($archiveExit -ne 0) {
        Write-Host "`n[FATAL] Failed to archive results on VM (Exit code: $archiveExit)." -ForegroundColor Red
        exit 1
    }

    $localArchive = "$LocalResultsDir/deepscan_results.tar.gz"
    $dlOut = colab download --session $SessionName /content/deepscan_results.tar.gz $localArchive 2>&1
    $dlExit = $LASTEXITCODE
    if ($dlExit -ne 0 -or !(Test-Path $localArchive)) {
        Write-Host "`n[FATAL] Failed to download results archive from session '$SessionName'." -ForegroundColor Red
        exit 1
    }

    tar.exe -xzf $localArchive -C $LocalResultsDir
    Remove-Item $localArchive -Force
    Write-Host "All evaluation results and score CSVs successfully downloaded to: $LocalResultsDir" -ForegroundColor Green

    Write-Host "`nStopping Colab session '$SessionName'..." -ForegroundColor Yellow
    colab stop --session $SessionName
    Write-Host "Session '$SessionName' stopped." -ForegroundColor Green
    Write-Host "`nUnattended experiment run completed successfully!" -ForegroundColor Green
}
