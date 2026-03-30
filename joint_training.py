"""
joint_training.py

Stage 2: End-to-end joint training of enhancement subnetworks
+ Faster R-CNN detector (paper Section III-D, eq. 8, 9, 10).

Loss (two-stage detector, eq. 10):
    L = L_E
      + (1/N+1) * sum_i( v_i * L_rpn_cls_i )
      + (1/N+1) * sum_i( L_rpn_reg_i )
      + L_cls + L_reg
where L_E = alpha * sum_i(L_E_i),  alpha=0.1

RPN uses original image features only (paper Section III-C).
ROI heads use fused weighted feature maps (eq. 7).

Run from project root:
    python3 joint_training.py

Outputs saved to joint_models/:
    model_clahe.pth, model_hist.pth, model_sharpen.pth,
    model_bilateral.pth, model_gamma.pth, detector.pth
"""

import os
import sys
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.image_list import ImageList

from enhancement.models.enhancement_net import EnhancementNet
from preprocessing.single_preprocess import preprocess_single_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ── Config ────────────────────────────────────────────────────────────────────

IMAGE_ROOT  = "dataset/1"
ANN_ROOT    = "dataset/annotations"
INPUT_DIR   = "enhancement/dataset/input"
OUTPUT_DIR  = "joint_models"

MODEL_PATHS = [
    "enhancement/model_clahe.pth",
    "enhancement/model_hist.pth",
    "enhancement/model_sharpen.pth",
    "enhancement/model_bilateral.pth",
    "enhancement/model_gamma.pth",
]

EPOCHS       = 12        # paper Section IV-E
BATCH_SIZE   = 1         # set higher if VRAM allows (e.g. 4 on L40S)
LR           = 0.01      # paper Section IV-E
MOMENTUM     = 0.9
WEIGHT_DECAY = 0.0001
WARMUP_ITERS = 500
ALPHA        = 0.1       # paper eq. 8
NUM_WORKERS  = 2

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── ExDark -> COCO label mapping ──────────────────────────────────────────────
# Faster R-CNN is COCO-pretrained; we reuse its label space.

EXDARK_TO_COCO = {
    "Bicycle":   2,
    "Boat":      9,
    "Bottle":    44,
    "Bus":       6,
    "Car":       3,
    "Cat":       17,
    "Chair":     57,
    "Cup":       47,
    "Dog":       18,
    "Motorbike": 4,
    "People":    1,
    "Table":     67,
}

# ── File index ────────────────────────────────────────────────────────────────

def build_index(root, exts):
    m = {}
    for r, _, files in os.walk(root):
        for f in files:
            if any(f.endswith(e) for e in exts):
                m[f] = os.path.join(r, f)
    return m

image_map = build_index(IMAGE_ROOT, [".jpg", ".png", ".jpeg"])
ann_map   = build_index(ANN_ROOT,   [".txt"])
print(f"Images: {len(image_map)} | Annotations: {len(ann_map)}")

# ── Annotation parser ─────────────────────────────────────────────────────────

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
            boxes.append([x, y, x + w, y + h])
            labels.append(EXDARK_TO_COCO[cls])
    return boxes, labels

# ── On-the-fly filter targets (same as generate_targets.py) ───────────────────

_clahe          = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

def compute_targets(y_np):
    """y_np: uint8 (224,224).  Returns list of 5 uint8 arrays."""
    return [
        _clahe.apply(y_np),
        cv2.equalizeHist(y_np),
        cv2.filter2D(y_np, -1, _sharpen_kernel),
        cv2.bilateralFilter(y_np, 9, 75, 75),
        np.array(255 * (y_np / 255.0) ** 1.5, dtype=np.uint8),
    ]

# ── Dataset ───────────────────────────────────────────────────────────────────

class JointDataset(Dataset):

    def __init__(self):
        self.items = []
        for img_name in sorted(os.listdir(INPUT_DIR)):
            if not any(img_name.endswith(e) for e in [".png", ".jpg"]): continue
            base_name = img_name.replace("Y_", "", 1)
            txt_name  = base_name + ".txt"
            if base_name not in image_map or txt_name not in ann_map: continue
            boxes, labels = parse_annotation(ann_map[txt_name])
            if not boxes: continue
            self.items.append({
                "image_path": image_map[base_name],
                "boxes":      boxes,
                "labels":     labels,
            })
        print(f"Joint dataset: {len(self.items)} images")

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        # preprocess: returns rgb(224x224), Y(1,1,224,224), Cr, Cb
        rgb_resized, Y, Cr, Cb = preprocess_single_image(item["image_path"])

        # Y: squeeze to (1,224,224) so dataloader stacks to (B,1,224,224)
        Y_tensor = torch.tensor(Y).float().squeeze(0)

        # detector input: 800x800 normalized
        det_np     = cv2.resize(rgb_resized, (800, 800))
        det_tensor = torch.tensor(det_np).permute(2, 0, 1).float() / 255.0

        # scale GT boxes to 800x800
        orig      = cv2.imread(item["image_path"])
        orig_h, orig_w = orig.shape[:2]
        sx, sy    = 800 / orig_w, 800 / orig_h
        scaled    = [[x1*sx, y1*sy, x2*sx, y2*sy] for x1,y1,x2,y2 in item["boxes"]]

        # ensure (N,4) shape even if 0 boxes
        if scaled:
            boxes_t  = torch.tensor(scaled,           dtype=torch.float32)
            labels_t = torch.tensor(item["labels"],   dtype=torch.int64)
        else:
            boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,),   dtype=torch.int64)

        return {
            "Y":         Y_tensor,
            "Cr":        torch.tensor(Cr),
            "Cb":        torch.tensor(Cb),
            "det_input": det_tensor,
            "boxes":     boxes_t,
            "labels":    labels_t,
            "rgb":       torch.tensor(rgb_resized),
        }


def collate_fn(batch):
    # filter out empty-box samples
    batch = [b for b in batch if b["boxes"].shape[0] > 0]
    if not batch: return None
    return {
        "Y":         torch.stack([b["Y"]         for b in batch]),
        "Cr":        [b["Cr"]        for b in batch],
        "Cb":        [b["Cb"]        for b in batch],
        "det_input": torch.stack([b["det_input"] for b in batch]),
        "boxes":     [b["boxes"]     for b in batch],
        "labels":    [b["labels"]    for b in batch],
        "rgb":       [b["rgb"]       for b in batch],
    }

# ── Load models ───────────────────────────────────────────────────────────────

enh_nets = []
for path in MODEL_PATHS:
    net = EnhancementNet().to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    net.train()
    enh_nets.append(net)
print(f"Loaded {len(enh_nets)} enhancement subnetworks")

detector = fasterrcnn_resnet50_fpn(weights="DEFAULT")
detector = detector.to(device)
detector.train()
backbone = detector.backbone

# ── Optimizer ─────────────────────────────────────────────────────────────────

all_params = [p for net in enh_nets for p in net.parameters()]
all_params += list(detector.parameters())

optimizer = optim.SGD(all_params, lr=LR, momentum=MOMENTUM,
                      weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
mse       = nn.MSELoss()

warmup_start = LR / 3.0
total_iters  = 0

def apply_warmup(it):
    if it >= WARMUP_ITERS: return
    lr = warmup_start + (LR - warmup_start) * it / WARMUP_ITERS
    for pg in optimizer.param_groups: pg["lr"] = lr

# ── Dataset / loader ──────────────────────────────────────────────────────────

dataset = JointDataset()
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                     num_workers=NUM_WORKERS, collate_fn=collate_fn,
                     pin_memory=(device.type == "cuda"))

# ── Training loop ─────────────────────────────────────────────────────────────

best_loss = float("inf")

for epoch in range(EPOCHS):

    tot_loss = enh_loss = det_loss = 0.0
    n_batches = 0

    for batch in loader:

        if batch is None: continue

        apply_warmup(total_iters)

        Y_batch    = batch["Y"].to(device)           # (B,1,224,224)
        det_inputs = batch["det_input"].to(device)   # (B,3,800,800)
        gt_boxes   = [b.to(device) for b in batch["boxes"]]
        gt_labels  = [l.to(device) for l in batch["labels"]]
        Cr_list    = batch["Cr"]
        Cb_list    = batch["Cb"]
        B          = Y_batch.shape[0]
        N          = len(enh_nets)

        # ── Cloud stage: N subnetworks ────────────────────────────────────────
        enhanced_list = []
        enh_losses    = []

        for i, net in enumerate(enh_nets):
            pred = net(Y_batch)                      # (B,1,224,224)
            enhanced_list.append(pred)

            # on-the-fly targets
            tgts = []
            for b in range(B):
                y_np = (Y_batch[b, 0].detach().cpu().numpy() * 255).astype(np.uint8)
                t    = compute_targets(y_np)[i].astype(np.float32) / 255.0
                tgts.append(torch.tensor(t).unsqueeze(0).unsqueeze(0))
            t_batch = torch.cat(tgts, dim=0).to(device)
            enh_losses.append(mse(pred, t_batch))

        # eq. 6: dynamic weights
        losses_stack = torch.stack(enh_losses)                       # (N,)
        weights      = (1 - losses_stack / losses_stack.sum()) * (N / (N - 1))

        # eq. 8: L_E = alpha * sum(L_E_i)
        L_E = ALPHA * losses_stack.sum()

        # ── Edge stage: extract features one image at a time (VRAM-safe) ──────
        orig_feats = []
        for b in range(B):
            img_t = det_inputs[b:b+1]
            with torch.no_grad():
                f = backbone(img_t)
            orig_feats.append({k: f[k].detach() for k in f})

        enh_feats_list = []   # [subnetwork_i][sample_b]
        for i in range(N):
            feats_i = []
            for b in range(B):
                y_np  = (enhanced_list[i][b, 0].detach().cpu().numpy() * 255).astype(np.uint8)
                cr    = Cr_list[b].numpy()
                cb    = Cb_list[b].numpy()
                merged= cv2.merge([y_np, cr, cb])
                rgb   = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
                rgb   = cv2.resize(rgb, (800, 800))
                t     = torch.tensor(rgb).permute(2,0,1).float().unsqueeze(0).to(device) / 255.0
                with torch.no_grad():
                    f = backbone(t)
                feats_i.append({k: f[k].detach() for k in f})
            enh_feats_list.append(feats_i)

        # eq. 7: c_i = v_i * f_bone(I'_i),  c_0 = f_bone(I) (weight=1)
        # fuse all N+1 feature maps per sample
        fused_list = []
        for b in range(B):
            fused = {k: orig_feats[b][k].clone() for k in orig_feats[b]}
            for i in range(N):
                wi = float(weights[i])
                for k in fused:
                    fused[k] = fused[k] + enh_feats_list[i][b][k] * wi
            # normalise by N+1 to keep magnitude stable
            for k in fused:
                fused[k] = fused[k] / (N + 1)
            fused_list.append(fused)

        # Stack per-sample fused features back into a batch dict
        fused_batch = {k: torch.cat([fused_list[b][k] for b in range(B)], dim=0)
                       for k in fused_list[0]}

        # Stack orig features into batch dict (for RPN)
        orig_batch  = {k: torch.cat([orig_feats[b][k] for b in range(B)], dim=0)
                       for k in orig_feats[0]}

        # ── Detection loss (eq. 10) ───────────────────────────────────────────
        targets     = [{"boxes": gt_boxes[b], "labels": gt_labels[b]} for b in range(B)]
        image_sizes = [(800, 800)] * B
        images_list = ImageList(det_inputs, image_sizes)

        # RPN on original features only (paper Section III-C)
        rpn_out = detector.rpn(images_list, orig_batch, targets)
        if isinstance(rpn_out, tuple):
            rpn_losses, proposals = rpn_out
        else:
            rpn_losses, proposals = {}, rpn_out

        # ensure proposals is a list
        if isinstance(proposals, dict):
            proposals = list(proposals.values())

        # ROI heads on fused weighted features
        roi_out = detector.roi_heads(fused_batch, proposals, image_sizes, targets)
        roi_losses = roi_out[0] if isinstance(roi_out, tuple) else roi_out

        # weighted RPN cls loss (eq. 10: v_0=1 for original)
        mean_w    = weights.mean()
        L_rpn_cls = rpn_losses.get("loss_objectness",  torch.tensor(0., device=device)) * mean_w
        L_rpn_reg = rpn_losses.get("loss_rpn_box_reg", torch.tensor(0., device=device))
        L_cls     = roi_losses.get("loss_classifier",  torch.tensor(0., device=device))
        L_reg     = roi_losses.get("loss_box_reg",     torch.tensor(0., device=device))

        L_det = L_rpn_cls + L_rpn_reg + L_cls + L_reg

        # ── Total loss ────────────────────────────────────────────────────────
        loss = L_E + L_det

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=5.0)
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.empty_cache()

        tot_loss  += loss.item()
        enh_loss  += L_E.item()
        det_loss  += L_det.item()
        n_batches += 1
        total_iters += 1

    if total_iters >= WARMUP_ITERS:
        scheduler.step()

    if n_batches == 0: continue
    avg = tot_loss / n_batches
    print(f"Epoch {epoch:3d}  total={avg:.4f}  "
          f"enh={enh_loss/n_batches:.4f}  "
          f"det={det_loss/n_batches:.4f}  "
          f"lr={optimizer.param_groups[0]['lr']:.6f}")

    if avg < best_loss:
        best_loss = avg
        for i, net in enumerate(enh_nets):
            name = os.path.basename(MODEL_PATHS[i])
            torch.save(net.state_dict(), os.path.join(OUTPUT_DIR, name))
        torch.save(detector.state_dict(), os.path.join(OUTPUT_DIR, "detector.pth"))
        print(f"  -> saved best ({best_loss:.4f})")

    if (epoch + 1) % 3 == 0:
        torch.save({
            "epoch": epoch, "best_loss": best_loss,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, os.path.join(OUTPUT_DIR, "checkpoint.pth"))

print(f"\nDone. Best loss: {best_loss:.4f} | Models in {OUTPUT_DIR}/")
