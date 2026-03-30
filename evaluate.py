"""
evaluate.py

Evaluates the full pipeline on the ExDark dataset.
Reports Precision, Recall, F1 at IoU=0.5 for:
  - Baseline  : plain Faster R-CNN (no enhancement)
  - Enhanced  : full cloud+edge pipeline

Also reports per-class breakdown.

Usage (run from project root):
    python3 evaluate.py [--score_thresh 0.3] [--max_images 300] [--no_joint]

NOTE: For a clean test, use imageclasslist.txt to filter test-split images only.
      Without it, results include training images (upper bound).
"""

import os
import cv2
import argparse
import torch
import numpy as np
from tqdm import tqdm
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.image_list import ImageList

from enhancement.models.enhancement_net import EnhancementNet
from preprocessing.single_preprocess import preprocess_single_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Config ────────────────────────────────────────────────────────────────────

IMAGE_ROOT = "dataset/1"
ANN_ROOT   = "dataset/annotations"
INPUT_DIR  = "enhancement/dataset/input"

EXDARK_TO_COCO = {
    "Bicycle":   2, "Boat":      9, "Bottle":   44,
    "Bus":       6, "Car":       3, "Cat":      17,
    "Chair":    57, "Cup":      47, "Dog":      18,
    "Motorbike": 4, "People":    1, "Table":    67,
}

COCO_TO_EXDARK = {v: k for k, v in EXDARK_TO_COCO.items()}

# ── Helpers ───────────────────────────────────────────────────────────────────

def build_index(root, exts):
    m = {}
    for r, _, files in os.walk(root):
        for f in files:
            if any(f.endswith(e) for e in exts):
                m[f] = os.path.join(r, f)
    return m

def parse_annotation(path):
    boxes, labels = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"): continue
            parts = line.split()
            if len(parts) < 5: continue
            cls = parts[0]
            if cls not in EXDARK_TO_COCO: continue
            x, y, w, h = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            if w <= 0 or h <= 0: continue
            boxes.append([x, y, x+w, y+h])
            labels.append(EXDARK_TO_COCO[cls])
    return boxes, labels

def compute_iou(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (a[2]-a[0]) * (a[3]-a[1])
    areaB = (b[2]-b[0]) * (b[3]-b[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0

def match(pred_boxes, gt_boxes, iou_thresh=0.5):
    tp = fp = 0
    matched = set()
    for pb in pred_boxes:
        found = False
        for i, gb in enumerate(gt_boxes):
            if i in matched: continue
            if compute_iou(pb, gb) >= iou_thresh:
                tp += 1; matched.add(i); found = True; break
        if not found: fp += 1
    fn = len(gt_boxes) - len(matched)
    return tp, fp, fn

def scale_boxes(boxes, orig_h, orig_w):
    sx, sy = orig_w/800, orig_h/800
    return [[int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)]
            for x1,y1,x2,y2 in boxes]

# ── On-the-fly targets ────────────────────────────────────────────────────────

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
_skernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])

def compute_targets(y_np):
    return [
        _clahe.apply(y_np),
        cv2.equalizeHist(y_np),
        cv2.filter2D(y_np, -1, _skernel),
        cv2.bilateralFilter(y_np, 9, 75, 75),
        np.array(255*(y_np/255.0)**1.5, dtype=np.uint8),
    ]

# ── Load models ───────────────────────────────────────────────────────────────

def load_models(use_joint):
    joint = "joint_models"
    enh_names = ["model_clahe.pth","model_hist.pth","model_sharpen.pth",
                 "model_bilateral.pth","model_gamma.pth"]
    enh_nets = []
    for name in enh_names:
        path = os.path.join(joint if (use_joint and os.path.isdir(joint)) else "enhancement", name)
        net  = EnhancementNet().to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        net.eval()
        enh_nets.append(net)

    det = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    jdet = os.path.join(joint, "detector.pth")
    if use_joint and os.path.exists(jdet):
        det.load_state_dict(torch.load(jdet, map_location=device, weights_only=True))
        print("Using jointly trained detector.")
    det = det.to(device).eval()
    return enh_nets, det

# ── Enhanced pipeline inference ───────────────────────────────────────────────

def run_enhanced(enh_nets, det, image_path):
    rgb_resized, Y, Cr, Cb = preprocess_single_image(image_path)
    Y_tensor = torch.tensor(Y).float().to(device)

    y_np    = (Y_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
    tgts    = compute_targets(y_np)
    crit    = torch.nn.MSELoss()
    enhanced, losses = [], []

    with torch.no_grad():
        for i, net in enumerate(enh_nets):
            pred = net(Y_tensor)
            enhanced.append(pred)
            t    = torch.tensor(tgts[i].astype(np.float32)/255.).unsqueeze(0).unsqueeze(0).to(device)
            losses.append(crit(pred, t))

    L = torch.stack(losses)
    N = len(losses)
    weights = (1 - L / L.sum()) * (N / (N-1))
    weights = weights.detach().cpu().numpy()

    backbone = det.backbone
    det_in   = cv2.resize(rgb_resized, (800, 800))
    det_t    = (torch.tensor(det_in).permute(2,0,1).float()/255.).unsqueeze(0).to(device)

    with torch.no_grad():
        orig_feat = backbone(det_t)

    enh_feats = []
    for i in range(N):
        y_np_i = (enhanced[i].squeeze().cpu().numpy()*255).astype(np.uint8)
        merged = cv2.merge([y_np_i, Cr, Cb])
        rgb    = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
        rgb    = cv2.resize(rgb, (800,800))
        t      = (torch.tensor(rgb).permute(2,0,1).float()/255.).unsqueeze(0).to(device)
        with torch.no_grad():
            enh_feats.append(backbone(t))

    fused = {k: orig_feat[k].clone() for k in orig_feat}
    for i in range(N):
        for k in fused:
            fused[k] = fused[k] + enh_feats[i][k] * float(weights[i])
    for k in fused:
        fused[k] = fused[k] / (N+1)

    image_sizes = [(800,800)]
    images_list = ImageList(det_t, image_sizes)

    with torch.no_grad():
        props, _ = det.rpn(images_list, orig_feat)
        dets, _  = det.roi_heads(fused, props, image_sizes)
        dets     = det.transform.postprocess(dets, image_sizes, image_sizes)

    return dets

# ── Main evaluation ───────────────────────────────────────────────────────────

def evaluate(args):
    image_map = build_index(IMAGE_ROOT, [".jpg",".png",".jpeg"])
    ann_map   = build_index(ANN_ROOT,   [".txt"])
    print(f"Images: {len(image_map)} | Annotations: {len(ann_map)}")

    # build eval list
    eval_items = []
    for img_name in sorted(os.listdir(INPUT_DIR)):
        if not any(img_name.endswith(e) for e in [".png",".jpg"]): continue
        base_name = img_name.replace("Y_","",1)
        txt_name  = base_name + ".txt"
        if base_name not in image_map or txt_name not in ann_map: continue
        eval_items.append({
            "image_path": image_map[base_name],
            "ann_path":   ann_map[txt_name],
        })

    if args.max_images > 0:
        eval_items = eval_items[:args.max_images]
    print(f"Evaluating {len(eval_items)} images")

    enh_nets, det = load_models(not args.no_joint)

    # per-class counters
    classes = list(EXDARK_TO_COCO.keys())
    base_stats = {c: [0,0,0] for c in classes}  # tp, fp, fn
    enh_stats  = {c: [0,0,0] for c in classes}

    base_total = [0,0,0]
    enh_total  = [0,0,0]

    for item in tqdm(eval_items, desc="Evaluating"):
        image = cv2.imread(item["image_path"])
        if image is None: continue

        orig_h, orig_w = image.shape[:2]
        gt_boxes, gt_labels = parse_annotation(item["ann_path"])
        if not gt_boxes: continue

        # separate GT by class
        gt_by_class = {c: [] for c in classes}
        for box, lbl in zip(gt_boxes, gt_labels):
            cls = COCO_TO_EXDARK.get(lbl)
            if cls: gt_by_class[cls].append(box)

        # ── Baseline ──────────────────────────────────────────────────────────
        base_in = cv2.resize(image, (800,800))
        base_t  = (torch.tensor(base_in).permute(2,0,1).float()/255.).unsqueeze(0).to(device)
        with torch.no_grad():
            base_det = det(base_t)

        base_boxes  = base_det[0]["boxes"].cpu().numpy()
        base_scores = base_det[0]["scores"].cpu().numpy()
        base_labels = base_det[0]["labels"].cpu().numpy()

        base_by_class = {c: [] for c in classes}
        for box, lbl, score in zip(base_boxes, base_labels, base_scores):
            if score < args.score_thresh: continue
            cls = COCO_TO_EXDARK.get(int(lbl))
            if cls:
                x1,y1,x2,y2 = box
                base_by_class[cls].append([
                    int(x1*orig_w/800), int(y1*orig_h/800),
                    int(x2*orig_w/800), int(y2*orig_h/800)
                ])

        # ── Enhanced ──────────────────────────────────────────────────────────
        enh_det = run_enhanced(enh_nets, det, item["image_path"])

        enh_boxes  = enh_det[0]["boxes"].cpu().numpy()
        enh_scores = enh_det[0]["scores"].cpu().numpy()
        enh_labels = enh_det[0]["labels"].cpu().numpy()

        enh_by_class = {c: [] for c in classes}
        for box, lbl, score in zip(enh_boxes, enh_labels, enh_scores):
            if score < args.score_thresh: continue
            cls = COCO_TO_EXDARK.get(int(lbl))
            if cls:
                x1,y1,x2,y2 = box
                enh_by_class[cls].append([
                    int(x1*orig_w/800), int(y1*orig_h/800),
                    int(x2*orig_w/800), int(y2*orig_h/800)
                ])

        # ── Per-class metrics ─────────────────────────────────────────────────
        for cls in classes:
            tp,fp,fn = match(base_by_class[cls], gt_by_class[cls])
            base_stats[cls][0] += tp
            base_stats[cls][1] += fp
            base_stats[cls][2] += fn
            base_total[0] += tp; base_total[1] += fp; base_total[2] += fn

            tp,fp,fn = match(enh_by_class[cls], gt_by_class[cls])
            enh_stats[cls][0] += tp
            enh_stats[cls][1] += fp
            enh_stats[cls][2] += fn
            enh_total[0] += tp; enh_total[1] += fp; enh_total[2] += fn

    # ── Print results ─────────────────────────────────────────────────────────
    def fmt(tp, fp, fn):
        p = tp / (tp + fp + 1e-6)
        r = tp / (tp + fn + 1e-6)
        f = 2*p*r / (p+r+1e-6)
        return p, r, f

    print("\n" + "="*70)
    print(f"{'':15s}  {'--- Baseline ---':>25s}  {'--- Enhanced ---':>25s}")
    print(f"{'Class':15s}  {'P':>6s}  {'R':>6s}  {'F1':>6s}    {'P':>6s}  {'R':>6s}  {'F1':>6s}")
    print("-"*70)

    for cls in classes:
        bp, br, bf = fmt(*base_stats[cls])
        ep, er, ef = fmt(*enh_stats[cls])
        print(f"{cls:15s}  {bp:6.3f}  {br:6.3f}  {bf:6.3f}    {ep:6.3f}  {er:6.3f}  {ef:6.3f}")

    print("-"*70)
    bp, br, bf = fmt(*base_total)
    ep, er, ef = fmt(*enh_total)
    print(f"{'OVERALL':15s}  {bp:6.3f}  {br:6.3f}  {bf:6.3f}    {ep:6.3f}  {er:6.3f}  {ef:6.3f}")
    print("="*70)

    print(f"\nDelta vs Baseline:")
    print(f"  Precision : {ep-bp:+.4f}")
    print(f"  Recall    : {er-br:+.4f}")
    print(f"  F1        : {ef-bf:+.4f}")
    print(f"\nScore threshold: {args.score_thresh}")
    print("NOTE: For clean metrics, filter with imageclasslist.txt (split=3 = test only).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score_thresh", type=float, default=0.3)
    parser.add_argument("--max_images",   type=int,   default=0,
                        help="0 = all images")
    parser.add_argument("--no_joint",     action="store_true")
    args = parser.parse_args()
    evaluate(args)
