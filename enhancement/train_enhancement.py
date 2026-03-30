"""
enhancement/train_enhancement.py

Stage 1: Pre-train each enhancement subnetwork independently
on a manually designed filter target (paper eq. 5, Algorithm 1).

Usage (run from project root):
    python3 enhancement/train_enhancement.py --target target_clahe  --out enhancement/model_clahe.pth
    python3 enhancement/train_enhancement.py --target target_hist    --out enhancement/model_hist.pth
    python3 enhancement/train_enhancement.py --target target_sharpen --out enhancement/model_sharpen.pth
    python3 enhancement/train_enhancement.py --target target_bilateral --out enhancement/model_bilateral.pth
    python3 enhancement/train_enhancement.py --target target_gamma   --out enhancement/model_gamma.pth

Or use the helper script:
    bash enhancement/train_all.sh
"""

import os
import cv2
import torch
import numpy as np
import argparse
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from enhancement.models.enhancement_net import EnhancementNet


# ── Dataset ───────────────────────────────────────────────────────────────────

class EnhancementDataset(Dataset):

    def __init__(self, input_dir, target_dir):
        self.input_dir  = input_dir
        self.target_dir = target_dir
        self.files = [
            f for f in os.listdir(input_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname  = self.files[idx]
        x_path = os.path.join(self.input_dir,  fname)
        y_path = os.path.join(self.target_dir, fname)

        x = cv2.imread(x_path, cv2.IMREAD_GRAYSCALE)
        y = cv2.imread(y_path, cv2.IMREAD_GRAYSCALE)

        if x is None: raise FileNotFoundError(x_path)
        if y is None: raise FileNotFoundError(y_path)

        x = cv2.resize(x, (224, 224)).astype(np.float32) / 255.0
        y = cv2.resize(y, (224, 224)).astype(np.float32) / 255.0

        # random horizontal flip (paper Section IV-E)
        if np.random.rand() > 0.5:
            x, y = x[:, ::-1].copy(), y[:, ::-1].copy()

        return (
            torch.tensor(x[np.newaxis]),   # (1, 224, 224)
            torch.tensor(y[np.newaxis]),
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target",       required=True,
                        help="Target subfolder name, e.g. target_clahe")
    parser.add_argument("--out",          required=True,
                        help="Output .pth path, e.g. enhancement/model_clahe.pth")
    parser.add_argument("--epochs",       type=int,   default=50)
    parser.add_argument("--batch_size",   type=int,   default=64)
    parser.add_argument("--lr",           type=float, default=0.01)
    parser.add_argument("--warmup_iters", type=int,   default=500)
    parser.add_argument("--num_workers",  type=int,   default=4)
    return parser.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = get_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    input_dir  = "enhancement/dataset/input"
    target_dir = os.path.join("enhancement/dataset", args.target)

    dataset = EnhancementDataset(input_dir, target_dir)
    val_size = max(1, int(len(dataset) * 0.1))
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [len(dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=(device.type == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=(device.type == "cuda"))

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────

    model     = EnhancementNet().to(device)
    criterion = nn.MSELoss()

    # paper Section IV-E: SGD, lr=0.01, momentum=0.9, weight_decay=0.0001
    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=0.0001)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    warmup_start = args.lr / 3.0
    total_iters  = 0

    def apply_warmup(it):
        if it >= args.warmup_iters: return
        lr = warmup_start + (args.lr - warmup_start) * it / args.warmup_iters
        for pg in optimizer.param_groups: pg["lr"] = lr

    # ── Training loop ─────────────────────────────────────────────────────────

    best_val = float("inf")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for epoch in range(args.epochs):

        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            apply_warmup(total_iters)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss  = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss  += loss.item()
            total_iters += 1

        if total_iters >= args.warmup_iters:
            scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                val_loss += criterion(model(x), y).item()

        avg_t = train_loss / len(train_loader)
        avg_v = val_loss   / len(val_loader)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}  train={avg_t:.5f}  val={avg_v:.5f}  lr={lr_now:.6f}")

        if avg_v < best_val:
            best_val = avg_v
            torch.save(model.state_dict(), args.out)
            print(f"  -> saved best ({best_val:.5f})")

    print(f"\nDone. Best val loss: {best_val:.5f} | Saved: {args.out}")


if __name__ == "__main__":
    main()