"""
edge_example.py

Single-image inference demo.
Runs the full cloud+edge pipeline on one image and saves detection result.

Usage (run from project root):
    python3 edge_example.py --image path/to/image.jpg

Uses jointly trained models from joint_models/ if available,
otherwise falls back to enhancement/ pre-trained models.
"""

import argparse
import os
import cv2
import torch
import numpy as np
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.image_list import ImageList

from enhancement.models.enhancement_net import EnhancementNet
from preprocessing.single_preprocess import preprocess_single_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── COCO class names for display ──────────────────────────────────────────────
COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# ── On-the-fly filter targets ─────────────────────────────────────────────────

_clahe          = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

def compute_targets(y_np):
    return [
        _clahe.apply(y_np),
        cv2.equalizeHist(y_np),
        cv2.filter2D(y_np, -1, _sharpen_kernel),
        cv2.bilateralFilter(y_np, 9, 75, 75),
        np.array(255 * (y_np / 255.0) ** 1.5, dtype=np.uint8),
    ]

# ── Load models ───────────────────────────────────────────────────────────────

def load_models(use_joint=True):
    joint_dir = "joint_models"
    enh_paths = [
        os.path.join(joint_dir if (use_joint and os.path.isdir(joint_dir)) else "enhancement",
                     name)
        for name in ["model_clahe.pth", "model_hist.pth", "model_sharpen.pth",
                     "model_bilateral.pth", "model_gamma.pth"]
    ]

    enh_nets = []
    for path in enh_paths:
        net = EnhancementNet().to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        net.eval()
        enh_nets.append(net)

    det = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    joint_det = os.path.join(joint_dir, "detector.pth")
    if use_joint and os.path.exists(joint_det):
        det.load_state_dict(torch.load(joint_det, map_location=device, weights_only=True))
        print("Loaded jointly trained detector.")
    det = det.to(device)
    det.eval()

    return enh_nets, det

# ── Cloud enhancement stage (Algorithm 1) ────────────────────────────────────

def cloud_enhance(enh_nets, Y_tensor):
    """
    Y_tensor: (1,1,224,224) float32 [0,1]
    Returns enhanced_images (list of tensors), weights (numpy array)
    """
    Y_tensor = Y_tensor.to(device)
    y_np     = (Y_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
    targets  = compute_targets(y_np)

    criterion = torch.nn.MSELoss()
    enhanced, losses = [], []

    with torch.no_grad():
        for i, net in enumerate(enh_nets):
            pred = net(Y_tensor)
            enhanced.append(pred)
            t    = torch.tensor(targets[i].astype(np.float32) / 255.0
                                ).unsqueeze(0).unsqueeze(0).to(device)
            losses.append(criterion(pred, t))

    L = torch.stack(losses)
    N = len(losses)
    # eq. 6
    weights = (1 - L / L.sum()) * (N / (N - 1))
    return enhanced, weights.detach().cpu().numpy()

# ── Edge detection stage (Algorithm 2) ───────────────────────────────────────

def edge_detect(det, enh_nets, image_path, score_thresh=0.3):

    rgb_resized, Y, Cr, Cb = preprocess_single_image(image_path)
    Y_tensor = torch.tensor(Y).float()

    # cloud stage
    enhanced, weights = cloud_enhance(enh_nets, Y_tensor)
    N = len(enhanced)

    backbone = det.backbone

    # original image features (weight=1)
    det_input  = cv2.resize(rgb_resized, (800, 800))
    det_tensor = (torch.tensor(det_input).permute(2,0,1).float()/255.0
                  ).unsqueeze(0).to(device)

    with torch.no_grad():
        orig_feat = backbone(det_tensor)

    # enhanced image features (weight=v_i)
    enh_feats = []
    for i in range(N):
        y_np   = (enhanced[i].squeeze().cpu().numpy() * 255).astype(np.uint8)
        merged = cv2.merge([y_np, Cr, Cb])
        rgb    = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
        rgb    = cv2.resize(rgb, (800, 800))
        t      = (torch.tensor(rgb).permute(2,0,1).float()/255.0
                  ).unsqueeze(0).to(device)
        with torch.no_grad():
            f = backbone(t)
        enh_feats.append(f)

    # eq. 7: fuse feature maps
    fused = {k: orig_feat[k].clone() for k in orig_feat}
    for i in range(N):
        for k in fused:
            fused[k] = fused[k] + enh_feats[i][k] * float(weights[i])
    for k in fused:
        fused[k] = fused[k] / (N + 1)

    # RPN on original, ROI on fused (paper Section III-C)
    image_sizes = [(800, 800)]
    images_list = ImageList(det_tensor, image_sizes)

    with torch.no_grad():
        proposals, _ = det.rpn(images_list, orig_feat)
        detections, _= det.roi_heads(fused, proposals, image_sizes)
        detections   = det.transform.postprocess(detections, image_sizes, image_sizes)

    return detections, rgb_resized, det_input

# ── Visualisation ─────────────────────────────────────────────────────────────

def draw_detections(image, detections, score_thresh=0.3, top_k=10):
    from torchvision.ops import nms

    boxes  = detections[0]["boxes"].detach().cpu()
    labels = detections[0]["labels"].detach().cpu().numpy()
    scores = detections[0]["scores"].detach().cpu()

    keep   = nms(boxes, scores, 0.5)
    boxes  = boxes[keep].numpy()
    scores = scores[keep].numpy()
    labels = labels[keep]

    idx = scores.argsort()[::-1][:top_k]
    boxes, scores, labels = boxes[idx], scores[idx], labels[idx]

    img = image.copy()
    h, w = img.shape[:2]
    th   = max(1, int(min(h, w) / 200))
    fs   = min(h, w) / 500.0

    for box, label, score in zip(boxes, labels, scores):
        if score < score_thresh: continue
        x1, y1, x2, y2 = box.astype(int)
        # scale from 800x800 back to image size
        x1 = int(x1 * w / 800); x2 = int(x2 * w / 800)
        y1 = int(y1 * h / 800); y2 = int(y2 * h / 800)
        name  = COCO_CLASSES[label] if label < len(COCO_CLASSES) else f"cls{label}"
        text  = f"{name} {score:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, th)
        (tw, texth), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(img, (x1, y1 - texth - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, text, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0,0,0), th, cv2.LINE_AA)

    return img

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",        required=True, help="Path to input image")
    parser.add_argument("--score_thresh", type=float, default=0.3)
    parser.add_argument("--no_joint",     action="store_true",
                        help="Use pre-trained (non-joint) models")
    parser.add_argument("--out_dir",      default="detection_result")
    args = parser.parse_args()

    enh_nets, det = load_models(use_joint=not args.no_joint)

    detections, rgb_resized, det_input = edge_detect(
        det, enh_nets, args.image, args.score_thresh
    )

    print(f"Detections: {len(detections[0]['boxes'])} boxes")
    for box, label, score in zip(
            detections[0]["boxes"].cpu().numpy(),
            detections[0]["labels"].cpu().numpy(),
            detections[0]["scores"].cpu().numpy()):
        if score >= args.score_thresh:
            name = COCO_CLASSES[label] if label < len(COCO_CLASSES) else f"cls{label}"
            print(f"  {name:15s}  score={score:.3f}  box={box.astype(int).tolist()}")

    vis = draw_detections(det_input, detections, score_thresh=args.score_thresh)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, os.path.basename(args.image))
    cv2.imwrite(out_path, vis)
    print(f"\nSaved: {out_path}")
