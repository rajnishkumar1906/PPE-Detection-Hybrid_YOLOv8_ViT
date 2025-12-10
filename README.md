Here is a **clean, professional, realistic, and recruiter-friendly README.md** for your PPE Detection System.
This version is concise, well-structured, and ideal for **GitHub portfolio use**.

---

# 🛡️ PPE Detection System – Hybrid YOLOv8 + Vision Transformer (ViT)

A practical Personal Protective Equipment (PPE) detection system that combines **YOLOv8** for person/PPE detection and a **Vision Transformer (ViT)** for multi-label PPE classification. The system evaluates whether individuals in an image are wearing required safety equipment such as **helmets, vests, gloves, and masks**, and produces a compliance score.

---

## 🚀 Features

* **Person Detection (YOLOv8):** Detects individuals in input images.
* **PPE Classification (ViT):** Determines whether each person is wearing specific PPE items.
* **Hybrid Fusion Pipeline:** Combines YOLO and ViT predictions for more reliable compliance scoring.
* **Automatic Annotation:** Generates cropped person images and labels for ViT training.
* **Web Interface (Flask):** Upload an image and view annotated detection + compliance results.
* **Modular Codebase:** Easily replace models, extend classes, or retrain with a custom dataset.

---

## 📁 Project Structure

```
PPE-Detection-Hybrid_YOLOv8_ViT/
│
├── app.py                   # Flask web interface
├── requirements.txt         # Dependencies
│
├── src/
│   ├── train_yolo.py        # YOLOv8 training script
│   ├── train_vit.py         # ViT training script
│   ├── extract_persons.py   # Crop person images detected by YOLO
│   ├── auto_label_ann.py    # Generate PPE labels for ViT training
│   ├── fuse_models.py       # Combine YOLO + ViT predictions
│   └── utils.py             # Helper functions
│
├── dataset/                 # Training/validation dataset
│   ├── train/images/
│   ├── valid/images/
│   └── test/images/
│
├── weights/                 # YOLO + ViT model weights
│
├── static/
│   ├── uploads/             # Input images
│   └── results/             # Output images
│
└── tmp/
    ├── persons/             # YOLO-cropped person images
    └── ann.json             # Auto-generated PPE annotations
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2️⃣ Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Dataset Setup

Prepare your dataset in this structure:

```
dataset/
 ├── train/images/
 ├── valid/images/
 └── test/images/
```

Make sure `data.yaml` is configured correctly for YOLOv8.

---

## 🧠 Training Workflow

### Train YOLOv8

```bash
python -c "from src.train_yolo import train_yolo; train_yolo('dataset/data.yaml', 'weights')"
```

### Extract person crops

```bash
python src/extract_persons.py
```

### Generate PPE annotation file

```bash
python src/auto_label_ann.py
```

### Train the ViT model

```bash
python -c "from src.train_vit import train_vit; train_vit('tmp/persons', 'tmp/ann.json', 'weights')"
```

---

## ▶️ Run the Web App

```bash
python app.py
```

Visit:

```
http://127.0.0.1:5000
```

Upload an image → View predicted PPE compliance.

---

## 📊 Performance (Realistic)

This project uses a small custom dataset, so performance varies. Typical results:

* **YOLOv8:** Reliable person detection in clear industrial images
* **ViT:** Moderate PPE classification accuracy depending on dataset size
* **Fusion:** More consistent compliance decisions than individual models

This is intended as a **learning and demonstration project**, not production-grade safety software.

---

## 🧩 Supported PPE Labels

```
['helmet', 'vest', 'gloves', 'mask']
```

Add or modify classes by updating the dataset + training scripts.

---

## 🚧 Future Improvements

* Expand dataset for better accuracy
* Add video inference
* Improve UI for real-time monitoring
* Add model evaluation metrics in the web dashboard

---

## 👤 Author

**Rajnish Kumar**
AI & Computer Vision Developer
[GitHub Profile](https://github.com/rajnishkumar1906)

---
