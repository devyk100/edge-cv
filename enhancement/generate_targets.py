"""
enhancement/generate_targets.py

Generates 5 filter target folders from preprocessed Y channel images.
Run ONCE before training:
    cd <project_root>
    python3 enhancement/generate_targets.py

Input  : enhancement/dataset/input/Y_*.png
Outputs: enhancement/dataset/target_{clahe,hist,sharpen,bilateral,gamma}/
"""

import cv2
import os
import numpy as np

INPUT_DIR = "enhancement/dataset/input"

TARGET_DIRS = {
    "target_clahe":    "enhancement/dataset/target_clahe",
    "target_hist":     "enhancement/dataset/target_hist",
    "target_sharpen":  "enhancement/dataset/target_sharpen",
    "target_bilateral":"enhancement/dataset/target_bilateral",
    "target_gamma":    "enhancement/dataset/target_gamma",
}

for d in TARGET_DIRS.values():
    os.makedirs(d, exist_ok=True)

clahe          = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".png", ".jpg"))]
print(f"Processing {len(files)} images...")

for i, fname in enumerate(files):
    path = os.path.join(INPUT_DIR, fname)
    img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    cv2.imwrite(os.path.join(TARGET_DIRS["target_clahe"],     fname), clahe.apply(img))
    cv2.imwrite(os.path.join(TARGET_DIRS["target_hist"],      fname), cv2.equalizeHist(img))
    cv2.imwrite(os.path.join(TARGET_DIRS["target_sharpen"],   fname), cv2.filter2D(img, -1, sharpen_kernel))
    cv2.imwrite(os.path.join(TARGET_DIRS["target_bilateral"], fname), cv2.bilateralFilter(img, 9, 75, 75))
    cv2.imwrite(os.path.join(TARGET_DIRS["target_gamma"],     fname),
                np.array(255 * (img / 255.0) ** 1.5, dtype=np.uint8))

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(files)}")

print("Done.")
