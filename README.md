# CNN-based Chest X-ray COVID-19 Classification (Binary & Multi-class)

This repository contains **five modular Jupyter notebooks** that implement a complete pipeline for COVID-19 chest X-ray image classification, covering:

1. **Data Loading & Augmentation**
2. **Model Definition (Binary & Multi-class)**
3. **Training with L2 Regularization & Early Stopping**
4. **Evaluation: Accuracy, Confusion Matrix, ROC/AUC**
5. **Interpretability: Grad-CAM Heatmaps**

---

## 📂 Notebooks Overview

### 1. `01_data_preprocessing_augmentation.ipynb`
- Loads binary and multi-class datasets using `torchvision.datasets.ImageFolder`.
- Applies strong augmentations for training and normalization for evaluation.
- Auto-generates a **synthetic dataset** if the expected folder structure is not found.

### 2. `02_models_binary_multiclass_pytorch.ipynb`
- Defines ResNet-18 architectures for **binary** (2 classes) and **multi-class** (3 classes).
- Saves initialized model states for reproducibility.

### 3. `03_training_early_stopping_l2.ipynb`
- Trains models with **Adam optimizer + weight decay** (L2 regularization).
- Implements **early stopping** on validation loss.
- Saves the best model weights to `/mnt/data/covid_xray_artifacts`.

### 4. `04_evaluation_metrics_roc_confusion.ipynb`
- Loads trained models and evaluates them on the test set.
- Prints **classification report** and **confusion matrix**.
- Plots **ROC curves** and computes **AUC** scores (binary and macro-averaged multi-class).

### 5. `05_interpretability_gradcam.ipynb`
- Generates **Grad-CAM** heatmaps to visualize important regions in the X-rays.
- Overlays heatmaps on the original images for better interpretability.

---

## 📁 Dataset Structure

Expected folder layout for **binary classification**:
```
DATA_DIR/binary/train/{covid, normal}
DATA_DIR/binary/val/{covid, normal}
DATA_DIR/binary/test/{covid, normal}
```

Expected folder layout for **multi-class classification** (example: covid, normal, other):
```
DATA_DIR/multiclass/train/{covid, normal, other}
DATA_DIR/multiclass/val/{covid, normal, other}
DATA_DIR/multiclass/test/{covid, normal, other}
```

If these folders are missing, the notebooks will **auto-create synthetic data** so you can run them end-to-end.

---

## ⚙️ Requirements

Python >= 3.8  
PyTorch >= 2.0  
torchvision  
scikit-learn  
matplotlib  
Pillow  
numpy  

Install dependencies with:
```bash
pip install torch torchvision scikit-learn matplotlib pillow numpy
```

---

## 🚀 Usage

1. Place your dataset in the expected folder structure OR run notebooks as-is to use synthetic data.
2. Update `DATA_DIR` or set the environment variable:
```bash
export XRAY_DATA_DIR=/path/to/your/dataset
```
3. Run notebooks in order: **01 → 05**.

---

## 📜 Notes

- Models are simple ResNet-18 backbones with replaced final FC layers.
- Grad-CAM is applied on the **last convolutional block** (`layer4[-1].conv2`).
- All saved models and artifacts go to `/mnt/data/covid_xray_artifacts` by default.
