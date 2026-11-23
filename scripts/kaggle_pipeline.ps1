[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("A", "R")]
    [string]$Chunk,

    [switch]$DownloadOnly,
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$KaggleExe = ".\venv\Scripts\kaggle.exe"
if (-not (Test-Path $KaggleExe)) {
    $KaggleExe = "kaggle"
}

$chunkUpper = $Chunk.ToUpper()
$chunkLower = $Chunk.ToLower()
$slug = "deepscan-runner-$chunkLower"
$kernelId = "adarshverma21/$slug"
$kernelDir = "kaggle_kernel_$chunkUpper"
$downloadDir = "results\kaggle_$chunkUpper"
$utf8 = New-Object System.Text.UTF8Encoding $false

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " DeepScan Kaggle Pipeline: Chunk $chunkUpper ($kernelId)" -ForegroundColor Cyan
Write-Host " Mode: $(if ($DryRun) {'DRY-RUN'} elseif ($DownloadOnly) {'DOWNLOAD-ONLY'} else {'PUSH & RUN'})" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan

# 1. Define Expected Files per Chunk
if ($chunkUpper -eq "A") {
    $expectedFiles = @(
        "eval_efficientnet_b4_holdout_NeuralTextures.json",
        "scores_efficientnet_b4_holdout_NeuralTextures.csv",
        "eval_legacy_xception_holdout_Deepfakes.json",
        "scores_legacy_xception_holdout_Deepfakes.csv",
        "eval_efficientnet_b4_holdout_Deepfakes.json",
        "scores_efficientnet_b4_holdout_Deepfakes.csv"
    )
    $datasetSources = @("adarshverma21/deepscan-data", "adarshverma21/deepscan-code")
    $codeSource = "scripts\kaggle_runner.py"
    $runnerFileName = "kernel_runner.py"
} else {
    $expectedFiles = @(
        "robustness_legacy_xception.json",
        "robustness_efficientnet_b4.json"
    )
    $datasetSources = @("adarshverma21/deepscan-data", "adarshverma21/deepscan-code", "adarshverma21/deepscan-ckpt")
    $codeSource = "scripts\kaggle_runner_robust.py"
    $runnerFileName = "kernel_runner_robust.py"
}

# 2. Generate Kernel Folder & Metadata
if (-not $DownloadOnly) {
    Write-Host "`n[1/4] Preparing kernel package in '$kernelDir'..." -ForegroundColor Yellow
    if ($DryRun) {
        Write-Host "  [DryRun] Would create directory '$kernelDir'"
        Write-Host "  [DryRun] Would copy '$codeSource' -> '$kernelDir\$runnerFileName'"
        Write-Host "  [DryRun] Would write '$kernelDir\kernel-metadata.json' with datasets: $($datasetSources -join ', ')"
    } else {
        New-Item -ItemType Directory -Force $kernelDir | Out-Null

        if ($chunkUpper -eq "A") {
            $codeContent = (Get-Content $codeSource -Raw) -replace 'CHUNK\s*=\s*"[^"]*"', 'CHUNK = "A"'
        } else {
            $codeContent = Get-Content $codeSource -Raw
        }
        [System.IO.File]::WriteAllText("$PWD\$kernelDir\$runnerFileName", $codeContent, $utf8)

        $metadata = @{
            id                  = $kernelId
            title               = $slug
            code_file           = $runnerFileName
            language            = "python"
            kernel_type         = "script"
            is_private          = $true
            enable_gpu          = $true
            enable_internet     = $true
            dataset_sources     = $datasetSources
            competition_sources = @()
            kernel_sources      = @()
        } | ConvertTo-Json -Depth 5
        [System.IO.File]::WriteAllText("$PWD\$kernelDir\kernel-metadata.json", $metadata, $utf8)
        Write-Host "  Kernel bundle prepared successfully." -ForegroundColor Green
    }

    # 3. Pre-flight Check: Ensure no deepscan kernel is running or queued
    Write-Host "`n[2/4] Pre-flight Check: Verifying Kaggle concurrency..." -ForegroundColor Yellow
    if ($DryRun) {
        Write-Host "  [DryRun] Would check 'kaggle kernels status $kernelId' before pushing."
    } else {
        $activeRunners = @("deepscan-runner-a", "deepscan-runner-r")
        foreach ($r in $activeRunners) {
            $statusRaw = & $KaggleExe kernels status "adarshverma21/$r" 2>&1 | Out-String
            if ($statusRaw -match 'status\s+"(KernelWorkerStatus\.)?(RUNNING|QUEUED)"') {
                Write-Error "ERROR: Kernel adarshverma21/$r is currently $Matches[2]! Cannot run concurrent kernels."
                exit 1
            }
        }
        Write-Host "  Concurrency check passed: No DeepScan kernels actively running." -ForegroundColor Green
    }

    # 4. Push Kernel
    Write-Host "`n[3/4] Pushing kernel to Kaggle..." -ForegroundColor Yellow
    if ($DryRun) {
        Write-Host "  [DryRun] Would execute: $KaggleExe kernels push -p $kernelDir --accelerator NvidiaTeslaT4"
    } else {
        & $KaggleExe kernels push -p $kernelDir --accelerator NvidiaTeslaT4
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Failed to push kernel to Kaggle! Exit code: $LASTEXITCODE"
            exit 1
        }
        Write-Host "  Kernel successfully pushed to Kaggle." -ForegroundColor Green
    }
} else {
    Write-Host "`n[Info] -DownloadOnly specified. Skipping kernel generation and push." -ForegroundColor Cyan
}

# 5. Polling Loop (Sleep 120s between checks)
Write-Host "`n[4/4] Monitoring execution on Kaggle..." -ForegroundColor Yellow
if ($DryRun) {
    Write-Host "  [DryRun] Would poll 'kaggle kernels status $kernelId' every 120s until COMPLETE."
    Write-Host "  [DryRun] On COMPLETE, would execute: $KaggleExe kernels output $kernelId -p $downloadDir"
    Write-Host "  [DryRun] Would merge output files into 'results\' (queue_log.txt -> queue_log_$chunkUpper.txt)."
    Write-Host "`n[DryRun] Validation completed successfully." -ForegroundColor Green
    exit 0
}

$pollCount = 0
$finalState = ""
while ($true) {
    $pollCount++
    $timeStr = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $statusRaw = (& $KaggleExe kernels status $kernelId 2>&1 | Out-String).Trim()

    if ($statusRaw -match 'status\s+"(KernelWorkerStatus\.)?([A-Za-z_]+)"') {
        $state = $Matches[2].ToUpper()
    } else {
        $state = "UNKNOWN"
    }

    Write-Host "[$timeStr] ($pollCount) ${kernelId}: $state"

    if ($state -eq "COMPLETE") {
        $finalState = "COMPLETE"
        Write-Host "`n>>> Kernel $kernelId FINISHED with status: COMPLETE! <<<" -ForegroundColor Green
        break
    } elseif ($state -eq "ERROR") {
        Write-Error "`n>>> Kernel $kernelId FAILED with status: ERROR! <<<"
        exit 1
    } elseif ($state -match "CANCEL") {
        Write-Error "`n>>> Kernel $kernelId was CANCELLED! <<<"
        exit 1
    }

    Start-Sleep -Seconds 120
}

# 6. Download and Merge Outputs
Write-Host "`nDownloading results to '$downloadDir'..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force $downloadDir | Out-Null
& $KaggleExe kernels output $kernelId -p $downloadDir
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to download kernel outputs! Exit code: $LASTEXITCODE"
    exit 1
}

Write-Host "Merging downloaded files into 'results\'..." -ForegroundColor Yellow
$downloadedItems = Get-ChildItem -Path $downloadDir

foreach ($item in $downloadedItems) {
    if ($item.Name -eq "queue_log.txt") {
        $destPath = "results\queue_log_$chunkUpper.txt"
        Copy-Item -Path $item.FullName -Destination $destPath -Force
        Write-Host "  Copied log -> $destPath" -ForegroundColor Cyan
    } elseif ($item.PSIsContainer) {
        # Subdirectories like robust_scores
        $targetDir = "results\$($item.Name)"
        New-Item -ItemType Directory -Force $targetDir | Out-Null
        $subFiles = Get-ChildItem -Path $item.FullName
        foreach ($sf in $subFiles) {
            $destSubPath = "$targetDir\$($sf.Name)"
            if (Test-Path $destSubPath) {
                $existingBytes = [System.IO.File]::ReadAllBytes($destSubPath)
                $newBytes = [System.IO.File]::ReadAllBytes($sf.FullName)
                if (-not [System.Linq.Enumerable]::SequenceEqual($existingBytes, $newBytes)) {
                    $destSubPath = "$targetDir\$($sf.BaseName).new$($sf.Extension)"
                    Write-Host "  Content differs, saving as new -> $destSubPath" -ForegroundColor Yellow
                }
            }
            Copy-Item -Path $sf.FullName -Destination $destSubPath -Force
            Write-Host "  Merged -> $destSubPath" -ForegroundColor Green
        }
    } else {
        $destPath = "results\$($item.Name)"
        if (Test-Path $destPath) {
            $existingBytes = [System.IO.File]::ReadAllBytes($destPath)
            $newBytes = [System.IO.File]::ReadAllBytes($item.FullName)
            if (-not [System.Linq.Enumerable]::SequenceEqual($existingBytes, $newBytes)) {
                $destPath = "results\$($item.BaseName).new$($item.Extension)"
                Write-Host "  Content differs, saving as new -> $destPath" -ForegroundColor Yellow
            }
        }
        Copy-Item -Path $item.FullName -Destination $destPath -Force
        Write-Host "  Merged -> $destPath" -ForegroundColor Green
    }
}

# 7. Verify Expected Files Arrival
Write-Host "`n=== Verification of Arrived Files (Chunk $chunkUpper) ===" -ForegroundColor Cyan
$missingCount = 0
foreach ($ef in $expectedFiles) {
    $exists = Test-Path "results\$ef"
    if ($exists) {
        Write-Host "  [OK] results\$ef" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] results\$ef" -ForegroundColor Red
        $missingCount++
    }
}

if ($missingCount -gt 0) {
    Write-Error "Verification failed: $missingCount expected file(s) missing in 'results\'!"
    exit 1
} else {
    Write-Host "`nAll expected files arrived and verified successfully!" -ForegroundColor Green
}
