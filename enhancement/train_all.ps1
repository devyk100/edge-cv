# enhancement/train_all.ps1
# Trains all 5 enhancement subnetworks sequentially.
# Run from project root: .\enhancement\train_all.ps1

$ErrorActionPreference = "Stop"

$BATCH  = 32
$EPOCHS = 50

# Force Python to flush stdout immediately when piped
$env:PYTHONUNBUFFERED = "1"

$TARGETS = [ordered]@{
    "target_clahe"     = "enhancement/model_clahe.pth"
    "target_hist"      = "enhancement/model_hist.pth"
    "target_sharpen"   = "enhancement/model_sharpen.pth"
    "target_bilateral" = "enhancement/model_bilateral.pth"
    "target_gamma"     = "enhancement/model_gamma.pth"
}

New-Item -ItemType Directory -Force -Path "enhancement\logs" | Out-Null

foreach ($TARGET in $TARGETS.Keys) {
    $OUT = $TARGETS[$TARGET]
    $LOG = "enhancement\logs\train_$TARGET.log"

    Write-Host "=============================="
    Write-Host "Training: $TARGET -> $OUT"
    Write-Host "Log: $LOG"
    Write-Host "=============================="

    # -u flag forces unbuffered output in addition to PYTHONUNBUFFERED
    python -u -m enhancement.train_enhancement `
        --target      $TARGET  `
        --out         $OUT     `
        --epochs      $EPOCHS  `
        --batch_size  $BATCH   `
        --lr          0.01     `
        --num_workers 4        `
    2>&1 | Tee-Object -FilePath $LOG

    if ($LASTEXITCODE -ne 0) {
        Write-Error "Training failed for $TARGET (exit $LASTEXITCODE). Check $LOG"
        exit 1
    }

    Write-Host "Done: $OUT"
}

Write-Host ""
Write-Host "All 5 models trained."