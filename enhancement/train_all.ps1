# enhancement/train_all.ps1
# Trains all 5 enhancement subnetworks sequentially.
# Run from project root: .\enhancement\train_all.ps1
#
# Tweak --batch_size and --epochs based on your GPU:
#   RTX 3050 4GB  -> batch_size=32,  epochs=50
#   RTX 3080 10GB -> batch_size=128, epochs=50
#   L40S 48GB     -> batch_size=256, epochs=50

$ErrorActionPreference = "Stop"

$BATCH  = 32       # RTX 3050 4GB — use 32, not 64
$EPOCHS = 50

$TARGETS = @{
    "target_clahe"    = "enhancement/model_clahe.pth"
    "target_hist"     = "enhancement/model_hist.pth"
    "target_sharpen"  = "enhancement/model_sharpen.pth"
    "target_bilateral"= "enhancement/model_bilateral.pth"
    "target_gamma"    = "enhancement/model_gamma.pth"
}

New-Item -ItemType Directory -Force -Path "enhancement\logs" | Out-Null

foreach ($TARGET in $TARGETS.Keys) {
    $OUT = $TARGETS[$TARGET]
    $LOG = "enhancement\logs\train_$TARGET.log"

    Write-Host "=============================="
    Write-Host "Training: $TARGET -> $OUT"
    Write-Host "Log: $LOG"
    Write-Host "=============================="

    $proc = Start-Process -FilePath "python" `
        -ArgumentList "-m enhancement.train_enhancement",
                      "--target",      $TARGET,
                      "--out",         $OUT,
                      "--epochs",      $EPOCHS,
                      "--batch_size",  $BATCH,
                      "--lr",          "0.01",
                      "--num_workers", "4" `
        -NoNewWindow -PassThru -Wait `
        -RedirectStandardOutput $LOG `
        -RedirectStandardError  "$LOG.err"

    # Also print log to console
    Get-Content $LOG
    if (Test-Path "$LOG.err") { Get-Content "$LOG.err" }

    if ($proc.ExitCode -ne 0) {
        Write-Error "Training failed for $TARGET (exit code $($proc.ExitCode)). Check $LOG"
        exit 1
    }

    Write-Host "Done: $OUT"
}

Write-Host ""
Write-Host "All 5 models trained."