# ♻️ WasteSorter AI — Smart Waste Sorting & Recycling Assistant

An AI-powered waste classification system using **EfficientNetB0 Transfer Learning** to classify garbage images into recyclable categories with a rich analytics dashboard.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **AI Classification** | EfficientNetB0 CNN — plastic, paper, metal, glass, organic & more |
| 📊 **Analytics Dashboard** | Real-time pie chart, bar chart, timeline, scan history table |
| 💡 **Disposal Guidance** | Category-specific tips and step-by-step disposal instructions |
| 🎨 **Premium Dark UI** | Glassmorphism design with animated Plotly charts |
| 📋 **Session Tracking** | Tracks all predictions with timestamps and confidence scores |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Get the Dataset (for training)

Download the **Garbage Classification V2** dataset from Kaggle:
> https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2

Extract it into the `dataset/` folder:

```
waste-classifier/
└── dataset/
    ├── plastic/
    ├── paper/
    ├── metal/
    ├── glass/
    ├── cardboard/
    ├── trash/
    └── organic/
```

### 3. Train the Model

```bash
python train.py
```

Optional flags:
```bash
python train.py --epochs_phase1 20 --epochs_phase2 30 --batch_size 32 --data_dir dataset
```

The trained model is saved to `model/waste_classifier.keras`.

### 4. Run the App

```bash
streamlit run app.py
```

> **Demo mode:** The app works without a trained model — the Analytics tab is pre-seeded with example data and the UI renders fully. Predictions require a trained model.

---

## 🧠 Model Architecture

```
Input (224×224×3)
  → Data Augmentation (flip, rotate, zoom, contrast)
  → EfficientNetB0 Backbone (ImageNet weights)
  → GlobalAveragePooling2D
  → BatchNormalization
  → Dense(256, ReLU) + Dropout(0.4)
  → Dense(N, Softmax)
```

**Two-phase Transfer Learning:**
- **Phase 1** — Backbone frozen, train classification head (Adam, LR=1e-3)
- **Phase 2** — Fine-tune top 30 backbone layers (Adam, LR=1e-4)

---

## 📂 Project Structure

```
waste-classifier/
├── app.py              # Streamlit multi-tab web app
├── train.py            # CNN training pipeline
├── requirements.txt    # Python dependencies
├── dataset/            # ← Put Kaggle dataset here
├── model/
│   ├── waste_classifier.keras   # Trained model (after training)
│   └── class_names.json         # Category labels
└── utils/
    ├── predictor.py       # Model inference wrapper
    └── session_store.py   # Session analytics state manager
```

---

## 📊 Analytics Dashboard

The dashboard auto-populates with demo scan data on first launch. After real predictions, it shows:
- **KPIs** — Total scans, unique categories, most common waste, average confidence
- **Pie chart** — Waste distribution breakdown
- **Bar chart** — Category scan counts
- **Scatter plot** — Confidence scores over session timeline
- **History table** — All recent scans with timestamps

---

## 🛠 Tech Stack

- **Deep Learning:** TensorFlow 2.x, Keras, EfficientNetB0
- **Web App:** Streamlit
- **Charts:** Plotly Express + Graph Objects
- **Data:** NumPy, Pandas
- **Image:** Pillow (PIL)
