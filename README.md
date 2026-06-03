# 🫁 Explainable AI for Chest X-Ray Classification

> **AIMS DTU Research Internship 2026** · Explainable Computer Vision  
> ViT-Base/16 · EigenGradCAM · GMAR · SHAP · Novel EBLI Metric

[![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-orange?logo=googlecolab)](https://colab.research.google.com)

---

## 📋 Overview

This project presents a multi-factor explainability audit of a **Vision Transformer (ViT-Base/16)** trained on a three-class chest X-ray dataset achieving **98.85% accuracy**. Two XAI methods — **EigenGradCAM** (gradient-based) and **GMAR** (attention rollout) — are rigorously benchmarked across five quantitative metrics, plus a novel **Entropy-Bounded Localization Index (EBLI)** proposed to penalize diffuse saliency maps.

### Key Results

| Method | Combined Score | AOPC | EBLI |
|---|---|---|---|
| **EigenGradCAM** | **0.4040** | **0.3701** | **0.0222** |
| GMAR | 0.3998 | 0.0086 | 0.0201 |

> **Winner: EigenGradCAM** across all primary metrics.

---

## ⬇️ Downloads (Model + Dataset)

Both the **trained model** and **dataset** are available in the [GitHub Releases](../../releases/latest) tab — no manual training required.

| Asset | Size | Description |
|---|---|---|
| `model.pth` | ~330 MB | Pre-trained ViT-Base/16 weights (3-class chest X-ray) |
| `COVID_19_dataset.zip` | ~1.2 GB | Full dataset: train / val / test splits, 3 classes |

**How to download:**
1. Go to the [**Releases**](../../releases/latest) page of this repo
2. Under **Assets**, click `model.pth` and `COVID_19_dataset.zip` to download
3. Follow the setup steps below

---

## 📁 Project Structure

```
your_colab/
├── model.pth                     ← download from Releases
├── Research.ipynb                ← main notebook
├── data/
│   └── COVID_19_dataset/
│       ├── train/
│       │   ├── COVID/            (~800 images)
│       │   ├── Normal/           (~800 images)
│       │   └── Viral Pneumonia/  (~800 images)
│       ├── val/
│       │   ├── COVID/
│       │   ├── Normal/
│       │   └── Viral Pneumonia/
│       └── test/
│           ├── COVID/            (145 images)
│           ├── Normal/           (145 images)
│           └── Viral Pneumonia/  (145 images)
└── outputs/
    ├── confusion_matrix.png
    ├── eigengradcam_maps.png
    ├── gmar_maps.png
    ├── shap_maps_final.png
    ├── combined_scores.png
    ├── bonus_task_ebli_comparison.png
    └── final_evaluation_results.csv
```

---

## 🚀 How to Run (Google Colab — Recommended)

### Step 0 — Open Colab & Set GPU

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Upload `Research.ipynb` or open from GitHub
3. **Runtime → Change Runtime Type → T4 GPU → Save**

---

### Step 1 — Upload Files to Colab

**Option A: Upload directly (small session, files reset on disconnect)**

1. Click the 📁 folder icon in the left sidebar
2. Click the ⬆️ upload button
3. Upload `model.pth` — wait for it to appear
4. Upload `COVID_19_dataset.zip` — then run:

```python
!mkdir -p data
!unzip -q COVID_19_dataset.zip -d data/
```

**Option B: Download from Releases directly in Colab (recommended — no file reset)**

```python
# Replace YOUR_USERNAME and YOUR_REPO with actual values
!wget -q "https://github.com/YOUR_USERNAME/YOUR_REPO/releases/latest/download/model.pth"
!wget -q "https://github.com/YOUR_USERNAME/YOUR_REPO/releases/latest/download/COVID_19_dataset.zip"
!mkdir -p data
!unzip -q COVID_19_dataset.zip -d data/
print("Done!")
```

**Option C: Mount Google Drive (files persist across sessions)**

```python
from google.colab import drive
drive.mount('/content/drive')
# Then copy files from Drive:
# !cp '/content/drive/MyDrive/model.pth' .
# !cp '/content/drive/MyDrive/COVID_19_dataset.zip' .
# !unzip -q COVID_19_dataset.zip -d data/
```

---

### Step 2 — Verify Dataset Structure

```python
import os
base = 'data/COVID_19_dataset'
for split in ['train', 'val', 'test']:
    print(f"\n{split}:")
    for cls in ['COVID', 'Normal', 'Viral Pneumonia']:
        path = os.path.join(base, split, cls)
        if os.path.exists(path):
            count = len([f for f in os.listdir(path)
                         if f.lower().endswith(('.png','.jpg','.jpeg'))])
            print(f"  {cls}: {count} images")
        else:
            print(f"  {cls}: NOT FOUND ⚠️")
```

Expected output:
```
train:
  COVID: 800 images
  Normal: 800 images
  Viral Pneumonia: 800 images

val:
  COVID: 100 images
  Normal: 100 images
  Viral Pneumonia: 100 images

test:
  COVID: 145 images
  Normal: 145 images
  Viral Pneumonia: 145 images
```

---

### Step 3 — Run Cells in This Exact Order

| Cell | What it does |
|---|---|
| **Cell 1** | Install libraries (`transformers`, `pytorch-grad-cam`, `shap`, `timm`) |
| **Cell 2** | Imports + device setup |
| **Cell 3** | Dataset loader |
| **Cell 4** | Load model from `model.pth` |
| **Cell 5** | Classification metrics + confusion matrix |
| **Cell 6** | EigenGradCAM saliency maps |
| **Cell 7** | GMAR saliency maps |
| **Cell 8** | Quantitative evaluation + Combined Score |
| **Cell 9** | SHAP multi-class attribution |
| **Cell 10** | Bonus EBLI metric computation |
| **Drive** | Save all outputs to Google Drive |

#### Cell 1 — Install Libraries
```python
!pip install transformers pytorch-grad-cam shap timm -q
```

#### Cell 4 — Load Model
```python
import torch
from transformers import ViTForImageClassification

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224',
    num_labels=3,
    ignore_mismatched_sizes=True
)
model.load_state_dict(torch.load('model.pth', map_location=device))
model = model.to(device)
model.eval()
print(f"✅ Model loaded on {device}")
```

---

### Step 4 — Save Outputs to Google Drive

```python
from google.colab import drive
import shutil, os

drive.mount('/content/drive')
out = '/content/drive/MyDrive/COVID_Explainability_Outputs'
os.makedirs(out, exist_ok=True)

files = [
    'confusion_matrix.png',
    'eigengradcam_maps.png',
    'gmar_maps.png',
    'shap_maps_final.png',
    'combined_scores.png',
    'bonus_task_ebli_comparison.png',
    'final_evaluation_results.csv',
    'bonus_task_ebli_results.csv',
]
for f in files:
    if os.path.exists(f):
        shutil.copy(f, out)
        print(f"✅ Saved: {f}")
    else:
        print(f"⚠️  Not found: {f}")
```

---

## 🛠️ Common Errors & Fixes

| Error | Fix |
|---|---|
| `model is not defined` | Run Cell 4 first |
| `CUDA out of memory` | Runtime → Restart, run cells 1–4 again |
| `dataset not found` | Verify path is `data/COVID_19_dataset` |
| `model.pth not found` | Re-upload or re-download from Releases |
| `Session crashed` | Always run Cell 1 → Cell 4 in order after any crash |
| `FileNotFoundError on unzip` | Ensure zip downloaded fully; re-download if <100 MB |
| `ignore_mismatched_sizes warning` | Safe to ignore — expected for fine-tuned ViT |

---

## 📊 Results Summary

### Classification Performance (Test Set: 435 images)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| COVID-19 | 0.99 | 0.99 | 0.99 |
| Normal | 0.99 | 0.98 | 0.98 |
| Viral Pneumonia | 0.99 | 0.99 | 0.99 |
| **Overall** | **0.9885** | **0.9885** | **0.9885** |

### XAI Benchmark

| Method | Insertion AUC | Deletion AUC | AOPC | Entropy | Consistency | Combined |
|---|---|---|---|---|---|---|
| EigenGradCAM | 0.3308 | 0.3259 | −0.0085 | 13.54 | 0.9740 | **0.4040** |
| GMAR | 0.3330 | 0.3381 | −0.0167 | 15.48 | 0.9859 | 0.3998 |

### Novel EBLI Metric

| Method | Localization IoU ↑ | Entropy ↓ | EBLI ↑ |
|---|---|---|---|
| **EigenGradCAM** | 0.3001 | 13.54 | **0.0222** |
| GMAR | 0.3111 | 15.48 | 0.0201 |

> **EBLI = Localization IoU / Information Entropy** — penalizes diffuse maps that cover lesion area without focus.

---

## 🧠 Methods

- **EigenGradCAM** — PCA on gradient covariance at the final ViT layer; produces stable, lung-field-covering heatmaps
- **GMAR** — Gradient-weighted attention rollout across all 12 transformer layers; captures long-range dependencies but prone to diffusion
- **SHAP** — Game-theoretic pixel-level attribution; class-contrastive, gradient-independent
- **EBLI** — Novel metric proposed in this work; normalizes spatial overlap by map entropy

---

## 📦 Requirements

```
torch>=2.0
transformers>=4.35
pytorch-grad-cam>=1.4
shap>=0.43
timm>=0.9
numpy
pandas
matplotlib
seaborn
scikit-learn
Pillow
tqdm
```

Install all:
```bash
pip install transformers pytorch-grad-cam shap timm scikit-learn -q
```

---

## 📄 References

- Dosovitskiy et al. (2021). *An Image is Worth 16x16 Words.* ICLR 2021
- Selvaraju et al. (2017). *Grad-CAM.* ICCV 2017
- Abnar & Zuidema (2020). *Quantifying Attention Flow in Transformers.* ACL 2020
- Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017
- Chefer et al. (2021). *Transformer Interpretability Beyond Attention Visualization.* CVPR 2021

---

## 📝 License

MIT License — see [LICENSE](LICENSE)

---

> **AIMS DTU Research Internship 2026** · Explainable AI Track
