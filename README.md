<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=260&section=header&text=AI%20SnapPaint&fontSize=56&fontColor=ffffff&animation=fadeIn&fontAlignY=32&desc=Turn%20Any%20Photo%20Into%20a%20Stylish%20Image%20%E2%80%94%20Saif%27s%20AI%20Project&descAlignY=52&descSize=17" width="100%"/>

<br/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&duration=2800&pause=900&color=A855F7&center=true&vCenter=true&multiline=false&repeat=true&width=760&height=40&lines=Like+an+Instagram+filter+%E2%80%94+but+AI-painted+%F0%9F%8E%A8;Snap+a+photo.+Pick+a+style.+Done.;Built+with+%E2%9D%A4%EF%B8%8F+by+Saif+Ullah" alt="Typing SVG" />

<br/><br/>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.2-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-5.3-7952B3?style=for-the-badge&logo=bootstrap&logoColor=white)](https://getbootstrap.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](#-license)

[![Stars](https://img.shields.io/github/stars/saifullah857/ai-snappaint?style=for-the-badge&color=gold&logo=github)](https://github.com/saifullah857/ai-snappaint/stargazers)
[![Forks](https://img.shields.io/github/forks/saifullah857/ai-snappaint?style=for-the-badge&color=blue&logo=github)](https://github.com/saifullah857/ai-snappaint/network/members)
[![Issues](https://img.shields.io/github/issues/saifullah857/ai-snappaint?style=for-the-badge&color=red&logo=github)](https://github.com/saifullah857/ai-snappaint/issues)
[![Last Commit](https://img.shields.io/github/last-commit/saifullah857/ai-snappaint?style=for-the-badge&color=success&logo=git)](https://github.com/saifullah857/ai-snappaint/commits/main)

<br/>

**[🚀 Live Demo](#-quick-start)** · **[📖 How It Works](#-how-it-works)** · **[🖼️ Gallery](#️-style-transfer-gallery)** · **[⚙️ Setup](#️-installation)** · **[🧠 Training](#-training-your-own-decoder)**

</div>

---

## 📌 Overview

**AI SnapPaint** turns your photos into art — just like an Instagram or Snapchat filter, except instead of a simple color tweak, an AI actually **repaints your photo in the style of any picture you give it** (a famous painting, a sketch, a texture — anything). Upload a photo, pick a style, and get your result back in seconds.

Built by **Saif Ullah** as an end-to-end AI project — from training the model to shipping the web app.

Behind the scenes it's powered by a technique called **AdaIN (Adaptive Instance Normalization)**, a deep-learning method that copies the "look and feel" (colors, brush strokes, texture) of one image onto another — without needing to retrain anything for each new style.

> 🧵 Your photo → the AI looks at both images → borrows the "look" of the style photo → paints it onto yours → done.

<div align="center">
<img src="https://user-images.githubusercontent.com/74038190/213866269-5d00981c-7c98-46d7-8a8e-16f462f15227.gif" width="500">
</div>

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🎨 Unlimited "Filters"
Any image can be a filter — a Van Gogh painting, a sketch, a texture. No retraining per style, thanks to AdaIN's statistics-alignment trick.

### ⚡ Instant Results
A single encoder–decoder forward pass produces your filtered photo in seconds — unlike classic Gatys-style iterative optimization.

### 🎚️ Filter Intensity (α)
An interpolation `alpha` parameter blends content and style features — just like an intensity slider on Instagram/Snapchat filters.

</td>
<td width="50%">

### 🌐 Polished Web Interface
A dark, glassmorphic **Bootstrap 5** UI (Orbitron + Inter fonts, gradient headers, blurred cards) for drag-and-drop uploads.

### 🧠 Custom-Trained Decoder
Ships with a decoder (`decoder_final.pth`) trained from scratch against a frozen, normalized VGG encoder using content + multi-layer style loss.

### 🚀 Deployment Ready
Includes a `Procfile` and `gunicorn` entry point for one-click deployment to Heroku-style PaaS platforms.

</td>
</tr>
</table>

---

## 🖼️ Style Transfer Gallery

<div align="center">

| Content | Style | Result |
|:---:|:---:|:---:|
| <img src="Demo_IO_Images/i-p/i_p image.jpg" width="220"/> | <img src="Demo_IO_Images/i-p/style 1.png" width="220"/> | <img src="Demo_IO_Images/o-p/o_p style 1.jpg" width="220"/> |
| <img src="Demo_IO_Images/i-p/i_p image.jpg" width="220"/> | <img src="Demo_IO_Images/i-p/style 2.jpg" width="220"/> | <img src="Demo_IO_Images/o-p/o_p style 2.jpg" width="220"/> |

</div>

---

## 🧠 How It Works

The core algorithm lives in **`NST_Code/utils/`** and **`NST_Code/train.py`**, and is served through **`NST_Code/app.py`**.

```mermaid
flowchart LR
    A[Content Image] --> C[VGG Encoder<br/>frozen, normalized]
    B[Style Image] --> C
    C --> D["AdaIN<br/>align mean & std of<br/>content feats to style feats"]
    D --> E["alpha times AdaIN(c,s) plus (1-alpha) times c"]
    E --> F[Lightweight Decoder]
    F --> G[Stylized Output Image]

    style A fill:#818cf8,color:#fff
    style B fill:#f472b6,color:#fff
    style G fill:#22c55e,color:#fff
```

**Pipeline breakdown:**

1. **`VGGEncoder`** (`utils/models.py`) — a truncated, pre-normalized VGG-19 (up to `relu4_1`), split into 4 sequential blocks (`enc_1`–`enc_4`) and **frozen** (`requires_grad = False`).
2. **`adaptive_instance_normalization`** (`utils/utils.py`) — normalizes the content feature map, then rescales/shifts it using the **channel-wise mean & standard deviation** of the style feature map:
   ```
   AdaIN(c, s) = std(s) * ( (c - mean(c)) / std(c) ) + mean(s)
   ```
3. **Alpha blending** — `stylized_feats = alpha * AdaIN(c,s) + (1 - alpha) * c` lets you dial content-preservation vs. style-strength.
4. **`Decoder`** (`utils/models.py`) — a mirrored, upsampling conv-net (reflection-padded convs + nearest-neighbor upsampling) that inverts the AdaIN feature map back into an RGB image.
5. **Loss (during training)** — content loss (MSE between decoded and target AdaIN features) + multi-layer style loss (MSE of mean/std statistics across `enc_1`–`enc_4`), weighted and summed.

---

## 🗂️ Project Structure

```
ai-snappaint/
├── 📁 Demo_IO_Images/            # Sample input/output pairs shown in this README
│   ├── i-p/                      # Content & style inputs
│   └── o-p/                      # Stylized outputs
│
├── 📁 NST_Code/                  # Core application & model code
│   ├── app.py                    # Flask web app (upload -> stylize -> display)
│   ├── train.py                  # Decoder training script
│   ├── code.ipynb                # Exploration / experimentation notebook
│   ├── vgg_normalised.pth        # Pre-trained, normalized VGG-19 weights
│   │
│   ├── 📁 utils/
│   │   ├── models.py             # VGGEncoder + Decoder architectures
│   │   └── utils.py              # AdaIN, dataset loader, transforms
│   │
│   ├── 📁 templates/
│   │   └── index.html            # Animated glassmorphic Bootstrap UI
│   │
│   ├── 📁 static/uploads/        # Runtime user uploads & results
│   ├── 📁 content_data/          # Sample content images (COCO-style photos)
│   ├── 📁 style_data/            # Sample style / painting images
│   ├── 📁 examples/              # Extra example inputs/outputs
│   └── 📁 experiment/final_exp/  # Trained checkpoints, sample outputs, logs
│
├── requirements.txt              # Python dependencies
├── Procfile.txt                  # gunicorn start command (rename -> Procfile to deploy)
└── .gitignore
```

---

## ⚙️ Installation

### Prerequisites

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![pip](https://img.shields.io/badge/pip-latest-blue?style=flat-square&logo=pypi&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-optional-76B900?style=flat-square&logo=nvidia&logoColor=white)

### 1️⃣ Clone the repository

```bash
git clone https://github.com/saifullah857/ai-snappaint.git
cd ai-snappaint
```

### 2️⃣ Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Point the app to your decoder checkpoint

`app.py` currently loads the decoder from a hard-coded path — update it to a local, relative path before running:

```python
# NST_Code/app.py  (line ~38)
decoder.load_state_dict(torch.load('experiment/final_exp/decoder_final.pth'))
```

### 5️⃣ Run the app

```bash
cd NST_Code
python app.py
```

Then open **http://localhost:5000** in your browser. 🎉

---

## 🚀 Quick Start

1. Open the web app.
2. Upload your **photo** (the image you want to filter).
3. Pick a **"filter"** — any style image (painting, sketch, texture).
4. Adjust the **alpha** slider to control filter intensity (`0` = original photo, `1` = full filter).
5. Hit **Transfer Style** and download your art. 🎨

---

## 🧪 Training Your Own Decoder

The included `decoder_final.pth` was trained using `train.py` against the `content_data/` and `style_data/` folders. To retrain or fine-tune:

```bash
cd NST_Code
python train.py \
    --content_dir content_data \
    --style_dir style_data \
    --vgg vgg_normalised.pth \
    --experiment my_experiment \
    --epochs 20 \
    --batch_size 4 \
    --lr 1e-4 \
    --content_weight 1.0 \
    --style_weight 5
```

Checkpoints, optimizer states, and sample output grids are saved periodically to `experiment/<experiment_name>/`.

<details>
<summary>📋 <b>All training arguments</b></summary>

| Argument | Default | Description |
|---|---|---|
| `--content_dir` | `content_data` | Folder of content images |
| `--style_dir` | `style_data` | Folder of style images |
| `--vgg` | `vgg_normalised.pth` | Pre-trained VGG weights path |
| `--experiment` | `experiment1` | Run name (used for output folder) |
| `--final_size` | `256` | Final training crop size |
| `--content_size` / `--style_size` | `512` | Resize before crop |
| `--crop` | `True` | Random-crop images |
| `--batch_size` | `4` | Batch size |
| `--lr` | `1e-4` | Learning rate |
| `--lr_decay` | `5e-5` | LR decay factor |
| `--epochs` | `1` | Number of training epochs |
| `--content_weight` | `1.0` | Content loss weight |
| `--style_weight` | `5` | Style loss weight |
| `--log_interval` | `1` | Epochs between log prints |
| `--save_interval` | `2` | Epochs between checkpoint saves |
| `--resume` | `False` | Resume from checkpoint |

</details>

---

## 🛠️ Tech Stack

<div align="center">

![Python](https://img.shields.io/badge/-Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/-TorchVision-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/-Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Bootstrap](https://img.shields.io/badge/-Bootstrap-7952B3?style=for-the-badge&logo=bootstrap&logoColor=white)
![Pillow](https://img.shields.io/badge/-Pillow-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gunicorn](https://img.shields.io/badge/-Gunicorn-499848?style=for-the-badge&logo=gunicorn&logoColor=white)
![NumPy](https://img.shields.io/badge/-NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

</div>

| Layer | Technology |
|---|---|
| **Deep Learning** | PyTorch, TorchVision, custom VGG-19 encoder + decoder |
| **Backend** | Flask, Flask-WTF, Flask-Bootstrap, Werkzeug |
| **Frontend** | Bootstrap 5, custom CSS (glassmorphism), Font Awesome, Google Fonts |
| **Image Processing** | Pillow (PIL) |
| **Deployment** | Gunicorn + Procfile (Heroku-style) |

---

## 🗺️ Roadmap

- [ ] Add batch/multi-style transfer support
- [ ] Add GPU-accelerated deployment guide (Docker + CUDA)
- [ ] Expose alpha/style-strength as a live slider preview (AJAX, no page reload)
- [ ] Add REST API endpoint for programmatic access
- [ ] Publish pre-trained decoder as a downloadable release asset

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 👤 Author

<div align="center">

**Saif Ullah**
*AI/ML Engineer · Full-Stack Developer · Instructor*

[![GitHub](https://img.shields.io/badge/GitHub-saifullah857-181717?style=for-the-badge&logo=github)](https://github.com/saifullah857)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Saif%20Ullah%20Khalid-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/saif-ullah-khalid-412221379/)

<br/>

⭐ **If this project helped you, consider giving it a star!** ⭐

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=100&section=footer" width="100%"/>

</div>