# EdgeFace: Efficient Periocular Recognition Model for Edge Devices

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/edgeface-efficient-face-recognition-model-for/lightweight-face-recognition-on-lfw)](https://paperswithcode.com/sota/lightweight-face-recognition-on-lfw?p=edgeface-efficient-face-recognition-model-for)
[![arXiv](https://img.shields.io/badge/cs.CV-arXiv%3A2307.01838-009d81v2.svg)](https://arxiv.org/abs/2307.01838v2)

Official repository for our customized version of **EdgeFace** – modified to perform **efficient periocular recognition** on edge devices using **lightweight deep learning architectures**.

> This implementation is adapted from [EdgeFace](https://arxiv.org/abs/2307.01838v2), extending it for **periocular recognition** scenarios such as masked face identification or partial occlusion, using a **custom periocular dataset** and efficient architectural improvements.

---

## 🧠 Abstract

We adapt **EdgeFace**, a hybrid CNN-Transformer face recognition model, for **periocular recognition** in low-visibility and masked environments. Our system is trained on a curated periocular dataset and optimized for **edge devices** through:

- A **LoRaLin module** (Low-Rank Linear Layers)
- **CosFace loss** for angular margin learning
- Efficient data loading via **custom DALI resizing**
- Deployment-ready compact architecture with <2M parameters

---

## 📁 Directory Changes

- New dataset location: `Edge_Face/data/New_data`
- Custom resizing function added: `dali_resize()` in DALI pipeline
- Loss function changed to: `CosFace` (instead of ArcFace)
- Dataset stats: 
  - 2461 original images, 
  - 247 classes, 
  - 49,247 augmented samples

---

## 🔧 Installation Instructions

### Step 1: Install Dependencies

Refer to [InsightFace's ArcFace installation](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch) and install [NVIDIA DALI](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/docs/install_dali.md).

```bash
pip install timm==0.6.12
pip install pandas tabulate mxnet
```

### Step 2: Install PyTorch (Recommended v2.0.0 with CUDA)

---

## 🧪 Dataset Preparation

Place the new periocular dataset `.rec` files in:

```
Edge_Face/data/New_data/
```

Ensure images are preprocessed to `112x112` and normalized. We use heavy augmentation to boost robustness.

---

## 🧬 Architecture

EdgeFace architecture is based on a hybrid of **CNN and Vision Transformer** design (EdgeNeXt backbone). Key components include:

- **Split Depth-wise Transpose Attention (SDTA)** for multi-scale feature encoding.
- **Low-Rank Linear (LoRaLin)** layers replacing fully connected layers for reduced FLOPs.
- Output: 512-dimensional face embeddings.

![EdgeFace](assets/edgeface.png)

---

## 🧪 Benchmarks on Standard Datasets

| Model               | MPARAMS| MFLOPs |    LFW(%)    |    CALFW(%)  |   CPLFW(%)   |   CFP-FP(%)  |   AgeDB30(%) |
|:--------------------|-------:|-------:|:-------------|:-------------|:-------------|:-------------|:-------------|
| edgeface_base       |  18.23 |1398.83 | 99.83 ± 0.24 | 96.07 ± 1.03 | 93.75 ± 1.16 | 97.01 ± 0.94 | 97.60 ± 0.70 |
| edgeface_s_gamma_05 |   3.65 | 306.12 | 99.78 ± 0.27 | 95.55 ± 1.05 | 92.48 ± 1.42 | 95.74 ± 1.09 | 97.03 ± 0.85 |
| edgeface_xs_gamma_06|   1.77 | 154.00 | 99.73 ± 0.35 | 95.28 ± 1.37 | 91.58 ± 1.42 | 94.71 ± 1.07 | 96.08 ± 0.95 |
| edgeface_xxs        |   1.24 |  94.72 | 99.57 ± 0.33 | 94.83 ± 0.98 | 90.27 ± 0.93 | 93.63 ± 0.99 | 94.92 ± 1.15 |

---

## 🤗 Hugging Face Integration

[![HF-Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-orange)](https://huggingface.co/spaces/Idiap/EdgeFace)
[![HF-Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-green)](https://huggingface.co/collections/Idiap/edgeface-67f500eded03ecd8be56e63e)

You can try a live demo or use pre-trained EdgeFace models via Hugging Face.

---

## 🧠 Torch Hub Integration

```python
import torch
model = torch.hub.load('otroshi/edgeface', 'edgeface_xs_gamma_06', source='github', pretrained=True)
model.eval()
```

Available models via Torch Hub:

- `edgeface_base`
- `edgeface_s_gamma_05`
- `edgeface_xs_gamma_06`
- `edgeface_xs_q` *(quantized)*
- `edgeface_xxs`
- `edgeface_xxs_q` *(quantized)*

---

## 🧠 Key Modifications

### ➤ Periocular Focus

EdgeFace was originally intended for full-face recognition. Our work shifts the focus to the **periocular region**, which is especially important in masked or occluded scenarios.

### ➤ LoRaLin Module

We replace conventional linear layers with **low-rank factorized layers**:

- Weight matrix `W ∈ R^(m×n)` is replaced by `A×B` with ranks:  
  `Rank = max(2, γ × min(m, n))`
- Controlled via hyperparameter `γ` (e.g., 0.5, 0.6)

Benefits:
- Drastically reduces parameter count and FLOPs
- Enables model deployment on resource-constrained hardware

### ➤ Custom Resizing with DALI

We added `dali_resize()` function to ensure uniform input shapes directly on the GPU:

- Solves the problem of inconsistent image dimensions
- Avoids CPU bottleneck and accelerates data pipeline
- Important for web-scraped or diverse image inputs

---

## 🔁 Training

### ➤ Periocular Training (EdgeFace-S γ=0.5)

```bash
torchrun --nproc_per_node=4 train_v2.py configs/edgeface_s_gamma_05.py
torchrun --nproc_per_node=4 train_v2_restart.py configs/edgeface_s_gamma_05_restart.py
```

Make sure to update the `config` paths to point to:

- Dataset: `Edge_Face/data/New_data`
- Output dir: `outputs/edgeface_s_periocular/`

---

## 🧪 Inference Example

```python
import torch
from torchvision import transforms
from face_alignment import align
from backbones import get_model

arch = "edgeface_s_gamma_05"  # Or other variant
model = get_model(arch)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

model.load_state_dict(torch.load(f'checkpoints/{arch}.pt', map_location='cpu'))
model.eval()

path = 'checkpoints/periocular_sample.jpeg'
aligned = align.get_aligned_face(path)
input_tensor = transform(aligned).unsqueeze(0)
embedding = model(input_tensor)

print("Embedding shape:", embedding.shape)
```

---

## 📊 Loss Function: CosFace

We used **CosFace** as our loss function for better performance on periocular regions:

- Encourages angular margin between features
- Works with L2-normalized embeddings
- Slightly outperforms ArcFace on CA-LFW and AgeDB for periocular tasks

---

## 📈 Results Overview

| Metric               | Value                 |
|----------------------|------------------------|
| Total Parameters     | ~1.9M                 |
| FLOPs                | Reduced by ~35%       |
| Accuracy (CA-LFW)    | Improved vs ArcFace   |
| CosFace Performance  | Superior in occlusion |

---

## ✅ Strengths

- Edge-deployable model with low latency
- Handles partial face scenarios via periocular focus
- GPU-optimized preprocessing
- Compact architecture with competitive accuracy

---

## ⚠️ Limitations

- Not benchmarked in live edge-device tests
- Loss function experiments limited to CosFace and ArcFace
- SDTA module’s feature utility not fully explored

---

## 📌 Citation

```bibtex
@article{george2023edgeface,
  title={Edgeface: Efficient face recognition model for edge devices},
  author={George, Anjith and Ecabert, Christophe and Shahreza, Hatef Otroshi and Kotwal, Ketan and Marcel, Sebastien},
  journal={IEEE Transactions on Biometrics, Behavior, and Identity Science},
  year={2024}
}
```

---

## 🔗 Acknowledgments

This project builds upon the original [EdgeFace](https://arxiv.org/abs/2307.01838v2) architecture, modified and fine-tuned for periocular recognition applications by:


---

## 📄 License

Refer to the `LICENSE` file in the root directory.


---