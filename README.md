# Edge Computing Driven Low-Light Image Enhancement for Object Detection
## Implementation of Wu et al., IEEE TNSN 2023

---

## Project Structure

```
<project_root>/
├── dataset/
│   ├── 1/                          # ExDark images, one subfolder per class
│   │   ├── Bicycle/
│   │   ├── Boat/  ... (12 classes)
│   └── annotations/                # Annotation .txt files, same subfolder structure
│       ├── Bicycle/
│       │   └── 2015_00001.jpg.txt  # format: ClassName x y w h 0 0 0 0 0 0 0
│       └── ...
│
├── enhancement/
│   ├── models/
│   │   └── enhancement_net.py      # U-Net with dynamic filter + exposure map
│   ├── dataset/
│   │   ├── input/                  # auto-created by batch_preprocess.py
│   │   ├── target_clahe/           # auto-created by generate_targets.py
│   │   ├── target_hist/
│   │   ├── target_sharpen/
│   │   ├── target_bilateral/
│   │   └── target_gamma/
│   ├── generate_targets.py
│   ├── train_enhancement.py
│   └── train_all.sh
│
├── preprocessing/
│   ├── batch_preprocess.py
│   └── single_preprocess.py
│
├── joint_training.py               # Stage 2: end-to-end joint training
├── edge_example.py                 # Single-image inference demo
├── evaluate.py                     # Full dataset evaluation
└── README.md
```

---

## Setup

```bash
pip install torch torchvision opencv-python numpy tqdm
```

---

## Step-by-Step Instructions

### Step 1 — Preprocess images

Converts all ExDark images to grayscale Y-channel PNGs (224×224).

```bash
python3 preprocessing/batch_preprocess.py
```

Output: `enhancement/dataset/input/Y_<name>.png`

---

### Step 2 — Generate filter targets

Applies 5 manually designed filters to each Y image.
These are the training targets for Stage 1.

```bash
python3 enhancement/generate_targets.py
```

Output: `enhancement/dataset/target_{clahe,hist,sharpen,bilateral,gamma}/`

---

### Step 3 — Train enhancement subnetworks (Stage 1)

Trains 5 EnhancementNet models, one per filter target.
Each learns to simulate one filter using U-Net + dynamic filter + exposure map.

```bash
bash enhancement/train_all.sh
```

```powershell
.\enhancement\train_all.ps1
```

Or train individually:
```bash
python3 enhancement/train_enhancement.py --target target_clahe    --out enhancement/model_clahe.pth
python3 enhancement/train_enhancement.py --target target_hist     --out enhancement/model_hist.pth
python3 enhancement/train_enhancement.py --target target_sharpen  --out enhancement/model_sharpen.pth
python3 enhancement/train_enhancement.py --target target_bilateral --out enhancement/model_bilateral.pth
python3 enhancement/train_enhancement.py --target target_gamma    --out enhancement/model_gamma.pth
```

**GPU memory guide for --batch_size:**
- RTX 3050 4GB  → `--batch_size 32  --epochs 50`
- RTX 3080 10GB → `--batch_size 128 --epochs 50`
- L40S 48GB     → `--batch_size 256 --epochs 50`

---

### Step 4 — Joint end-to-end training (Stage 2)

Fine-tunes all 5 enhancement nets + Faster R-CNN together using
detection loss (paper Section III-D, eq. 8-10).

```bash
python3 joint_training.py
```

Output: `joint_models/model_*.pth` + `joint_models/detector.pth`

**Before running**, edit the BATCH_SIZE in joint_training.py:
- RTX 3050 4GB  → `BATCH_SIZE = 1`
- RTX 3080 10GB → `BATCH_SIZE = 2`
- L40S 48GB     → `BATCH_SIZE = 4`

---

### Step 5 — Run inference on a single image

```bash
python3 edge_example.py --image dataset/1/Bicycle/2015_00022.jpg
```

Options:
```
--score_thresh 0.3    # detection confidence threshold
--no_joint            # use pre-trained models instead of joint_models/
--out_dir result/     # output directory
```

---

### Step 6 — Evaluate on full dataset

```bash
python3 evaluate.py
```

Options:
```
--score_thresh 0.3    # detection confidence threshold
--max_images 300      # limit images (0 = all)
--no_joint            # use pre-trained models only
```

---

## Paper Details

| Parameter         | Value  | Source            |
|-------------------|--------|-------------------|
| Dynamic filter size | 7×7  | Table I           |
| Enhancement loss weight α | 0.1 | Section IV-B |
| Optimizer         | SGD    | Section IV-E      |
| Learning rate     | 0.01   | Section IV-E      |
| Momentum          | 0.9    | Section IV-E      |
| Weight decay      | 0.0001 | Section IV-E      |
| Warmup iterations | 500    | Section IV-E      |
| Epochs            | 12     | Section IV-E      |
| Backbone          | ResNet-50 + FPN | Section IV-E |
| Input Y size      | 224×224 | Section III-A    |
| Detector input    | 800×800 | edge_detection   |

## Paper Results (Table III, Proposed+FR)

| Metric | Value |
|--------|-------|
| AP     | 31.8  |
| AP50   | 62.2  |
| AP75   | 29.1  |

---

## Key Design Decisions

1. **Cloud stage**: N=5 subnetworks run in parallel on Y channel only (small, bandwidth-efficient)
2. **Dynamic weights** (eq. 6): Each subnetwork's contribution is weighted by how well it fits the current image's low-light condition
3. **RPN uses original image features** (Section III-C): Most stable for region proposals
4. **ROI heads use fused weighted features** (eq. 7): Enhancement informativeness weighted by v_i
5. **Joint training** (eq. 10): End-to-end gradient flow connects enhancement quality to detection performance
