"""
preprocessing/batch_preprocess.py

Converts all ExDark images to grayscale Y-channel PNGs
named Y_<original_stem>.png into enhancement/dataset/input/.

Run ONCE before anything else:
    cd <project_root>
    python3 preprocessing/batch_preprocess.py
"""

import cv2
import os
import numpy as np

IMAGE_ROOT = "dataset/1"
OUTPUT_DIR = "enhancement/dataset/input"

os.makedirs(OUTPUT_DIR, exist_ok=True)

total = 0
for root, _, files in os.walk(IMAGE_ROOT):
    for fname in files:
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        path    = os.path.join(root, fname)
        img     = cv2.imread(path)
        if img is None:
            continue

        resized = cv2.resize(img, (224, 224))
        ycrcb   = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
        Y, _, _ = cv2.split(ycrcb)

        stem    = os.path.splitext(fname)[0]
        outname = f"Y_{stem}.png"
        cv2.imwrite(os.path.join(OUTPUT_DIR, outname), Y)
        total += 1

print(f"Preprocessed {total} images -> {OUTPUT_DIR}")
