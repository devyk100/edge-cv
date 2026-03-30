"""
preprocessing/single_preprocess.py

Converts a single image to YCrCb color space.
Returns resized RGB, Y channel tensor (1,1,224,224), Cr and Cb arrays.
"""

import cv2
import numpy as np


def preprocess_single_image(image_path):
    """
    Load image and prepare Y channel for cloud enhancement stage.

    Returns:
        rgb_resized : np.ndarray  (224, 224, 3)  uint8  BGR
        Y           : np.ndarray  (1, 1, 224, 224)  float32  [0,1]
        Cr          : np.ndarray  (224, 224)  uint8
        Cb          : np.ndarray  (224, 224)  uint8
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")

    resized  = cv2.resize(img, (224, 224))
    ycrcb    = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)

    Y_float = Y.astype(np.float32) / 255.0
    Y_float = Y_float[np.newaxis, np.newaxis, :, :]   # (1,1,224,224)

    return resized, Y_float, Cr, Cb
