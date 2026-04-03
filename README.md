# GNR638: Machine Learning for Remote Sensing 2: Assignment 3

# Focal Loss for Dense Object Detection — From Scratch

Implementation of **"Focal Loss for Dense Object Detection"** from scratch in PyTorch, benchmarked against the official Torchvision RetinaNet.

> [!NOTE]
> The original paper used the `Detectron` library (Caffe2) for its results. This project reproduces the methodology from scratch in PyTorch and compares it against the modern `torchvision` RetinaNet.

**Analysis Blog:** [Analysis of Focal Loss for Dense Object Detection](https://medium.com/@pawankmeena846/analysis-of-the-paper-focal-loss-for-dense-object-detection-90384827f0e6)

---

## Files

| File | Description |
|------|-------------|
| `model.py` | RetinaNet: ResNet-50 backbone, FPN (P3–P7), classification & regression heads |
| `loss.py` | Focal loss, anchor generator, IoU-based anchor assignment, smooth L1 regression loss |
| `dataset.py` | Pascal VOC 2007 wrapper + `MockDataset` for quick dry-runs |
| `utils.py` | IoU computation, box encoding/decoding |
| `main.py` | Standalone training for the custom model only |
| `compare.py` | Side-by-side training + comparison table + loss curve plots |
| `Makefile` | Convenience targets for all commands |
| `requirements.txt` | Python dependencies |

---

## Setup

```bash
pip install -r requirements.txt
```
Or with Make:
```bash
make setup
```

Requires Python 3.8+. A CUDA GPU is strongly recommended.

---

## Testing (Quick Dry-Run)

Before downloading any dataset, verify the full pipeline on synthetic data:

```bash
python compare.py --mock --epochs 2 --batch-size 2
```
```bash
make mock        # same as above
```

This runs both models on 8 synthetic images with random boxes, prints per-epoch loss, shows a comparison table, and saves three loss-curve plots to `results/`. No download needed. Should complete in under 2 minutes on CPU.

---

## Usage

### Full VOC 2007 comparison (Adam optimizer — default)

Trains both models on VOC 2007 `trainval` and compares them:

```bash
python compare.py --epochs 12 --batch-size 16 --image-set trainval
```
```bash
make compare     # same as above
```

VOC 2007 (~460 MB) is auto-downloaded to `./data/` on first run.

---

### Paper-exact settings (SGD + LR decay)

Matches the paper's optimizer: SGD, momentum=0.9, weight decay=1e-4, lr decays ×0.1 at 60% and 80% of iterations:

```bash
python compare.py --epochs 12 --batch-size 16 --image-set trainval --optimizer sgd --lr 0.01
```
```bash
make compare-sgd   # same as above
```

> **Note:** The paper trains for 90k iterations on COCO with batch size 16. For VOC 2007 trainval (~5k images), 12 epochs at batch 16 ≈ 3,750 iterations — enough to demonstrate convergence.

---

### Train custom model only

```bash
python main.py --epochs 12 --batch-size 16 --image-set trainval
```
```bash
make train          # Adam
make train-sgd      # SGD lr=0.01
```

---

### All Makefile targets

| Target | Equivalent command |
|--------|-------------------|
| `make setup` | `pip install -r requirements.txt` |
| `make mock` | `compare.py --mock --epochs 2 --batch-size 2` |
| `make train` | `main.py --epochs 12 --batch-size 16 --image-set trainval` |
| `make train-sgd` | `main.py --epochs 12 --batch-size 16 --image-set trainval --optimizer sgd --lr 0.01` |
| `make compare` | `compare.py --epochs 12 --batch-size 16 --image-set trainval` |
| `make compare-sgd` | `compare.py --epochs 12 --batch-size 16 --image-set trainval --optimizer sgd --lr 0.01` |
| `make report` | Compile `report.tex` → `report.pdf` (runs pdflatex twice) |
| `make clean` | Removes `data/`, `results/`, `__pycache__/` |
| `make clean-report` | Removes LaTeX build artifacts and `report.pdf` |

---

## Benchmark Results

Trained on Pascal VOC 2007 `trainval` (5,011 images), 12 epochs, Adam lr=1e-4, batch=16, 512×512. GPU: NVIDIA RTX 4070 Laptop.

```
+--------------------------+--------------------+--------------------+
| Metric                   | Custom (Scratch)   | Torchvision        |
+--------------------------+--------------------+--------------------+
| Final Total Loss         | 0.0892             | 0.1491             |
|   Cls Loss               | 0.0756             | 0.1329             |
|   Reg Loss               | 0.0136             | 0.0162             |
| Training Time (s)        | 2816               | 2692               |
+--------------------------+--------------------+--------------------+
```

Per-epoch convergence (total loss):

| Epoch | Custom | Torchvision |
|------:|-------:|------------:|
| 1  | 0.7463 | 0.7072 |
| 2  | 0.4563 | 0.4793 |
| 4  | 0.2803 | 0.3265 |
| 6  | 0.1970 | 0.2520 |
| 8  | 0.1413 | 0.2061 |
| 10 | 0.1121 | 0.1727 |
| 12 | **0.0892** | 0.1491 |

**Plots** saved to `results/`:
- `total_loss.png` — combined focal + regression loss per epoch
- `cls_loss.png` — focal loss only (the paper's core contribution)
- `reg_loss.png` — smooth L1 regression loss per epoch

Full metrics are available in [benchmark_results.txt](file:///c:/Users/khand/Downloads/GNR%20Assignment%203/benchmark_results.txt).

---

## Implementation Details

### Architecture

- **Backbone**: ResNet-50 pretrained on ImageNet (stem + layer1 frozen)
- **Neck**: FPN, lateral + smooth convs, P3–P7 (256 channels each)
- **Classification head**: 4 × Conv(256, 3×3)-ReLU → Conv(9×K, 3×3) → sigmoid
- **Regression head**: 4 × Conv(256, 3×3)-ReLU → Conv(9×4, 3×3) — *separate weights from cls head*
- **Anchors**: 9 per FPN level (3 aspect ratios × 3 scales: 2⁰, 2^(1/3), 2^(2/3)); ~49k total for 512×512 input

### Focal Loss

```
FL(p_t) = −α_t (1 − p_t)^γ log(p_t)
```

- α = 0.25, γ = 2.0 (paper Table 1b optimal)
- Applied to all ~49k anchors per image (no sampling)
- Normalized per image by the number of positive anchors (paper §4.1)
- Prior initialization: `bias = −log((1−0.01)/0.01)` → prevents early training instability

### Anchor Assignment

| IoU range | Assignment |
|-----------|-----------|
| ≥ 0.5 | Foreground |
| < 0.4 | Background |
| [0.4, 0.5) | Ignored |

### Loss Functions

| Component | Our impl | Torchvision default | Patched to |
|-----------|----------|---------------------|------------|
| Classification | Focal loss (α=0.25, γ=2.0) | Same | — |
| Regression | Smooth L1 (β=1.0) | Plain L1 | Smooth L1 (β=1.0) |

Torchvision's regression head defaults to plain L1 (`_loss_type = 'l1'`). We monkey-patch it to `smooth_l1` with `beta=1.0` to match the paper and ensure a fair comparison.

---

## Paper Reference

Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).  
**Focal Loss for Dense Object Detection.** *ICCV 2017.*  
[arXiv:1708.02002](https://arxiv.org/abs/1708.02002)