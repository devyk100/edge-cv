#!/bin/bash
# enhancement/train_all.sh
# Trains all 5 enhancement subnetworks sequentially.
# Run from project root: bash enhancement/train_all.sh
#
# Tweak --batch_size and --epochs based on your GPU:
#   RTX 3050 4GB  -> batch_size=32,  epochs=50
#   RTX 3080 10GB -> batch_size=128, epochs=50
#   L40S 48GB     -> batch_size=256, epochs=50

set -e

BATCH=64
EPOCHS=50

declare -A TARGETS=(
    [target_clahe]="enhancement/model_clahe.pth"
    [target_hist]="enhancement/model_hist.pth"
    [target_sharpen]="enhancement/model_sharpen.pth"
    [target_bilateral]="enhancement/model_bilateral.pth"
    [target_gamma]="enhancement/model_gamma.pth"
)

mkdir -p enhancement/logs

for TARGET in "${!TARGETS[@]}"; do
    OUT="${TARGETS[$TARGET]}"
    LOG="enhancement/logs/train_${TARGET}.log"
    echo "=============================="
    echo "Training: $TARGET -> $OUT"
    echo "Log: $LOG"
    echo "=============================="
    python3 enhancement/train_enhancement.py \
        --target      "$TARGET"   \
        --out         "$OUT"      \
        --epochs      "$EPOCHS"   \
        --batch_size  "$BATCH"    \
        --lr          0.01        \
        --num_workers 4           \
        2>&1 | tee "$LOG"
    echo "Done: $OUT"
done

echo ""
echo "All 5 models trained."
