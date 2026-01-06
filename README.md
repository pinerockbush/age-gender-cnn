# Real-time Age and Gender Detection using CNN

A deep learning solution for real-time age and gender classification using Convolutional Neural Networks. This project secured **2nd runner-up position** at the MegaMind Tech AI Competition.

**Authors:** Aakar Dhakal, S M Rakib Hasan
**Institution:** BRAC University

## Overview

This project implements two CNN models to predict age groups (9 categories) and gender (binary classification) from facial images. The system performs real-time detection using webcam input with face detection and attribute prediction.

## Features

- **Age Classification:** Predicts 9 age groups (0-3, 3-13, 13-20, 20-30, 30-40, 40-50, 50-60, 60-70, 70+)
- **Gender Classification:** Binary classification (male/female)
- **Real-time Detection:** Live webcam inference with face detection
- **Custom CNN Architecture:** Optimized model with batch normalization and dropout
- **Data Augmentation:** Enhanced training for gender model

## Model Architecture

Both models share a similar CNN architecture:

```text
Input (96×96×3)
    ↓
Conv2D(32) → ReLU → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(64) × 2 → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(128) × 2 → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Dense(1024) → ReLU → BatchNorm → Dropout(0.5)
    ↓
Output (Sigmoid)
```

**Hyperparameters:**

- Optimizer: Adam (lr=1e-3)
- Loss: Binary Cross-Entropy
- Batch Size: 64
- Epochs: 100

## Dataset

### Age Model

- **Dataset:** [UTKFace](https://www.kaggle.com/datasets/jangedoo/utkface-new)
- **Size:** 20K+ diverse facial images
- **Format:** Filename encodes age, gender, race metadata

### Gender Model

- **Dataset:** [Custom Gender Dataset](https://drive.google.com/drive/folders/1QpYPpFLp0SCrj6cQsbebxg0ELX-KLrne?usp=drive_link)
- **Structure:** Organized in `man/` and `woman/` directories
- **Augmentation:** Rotation, shifting, shearing, zooming, flipping

## Pre-trained Models

Download ready-to-use models:

- [Age Model](https://drive.google.com/drive/folders/17MjfoJ-GanB2w03wp6rYaP3Qwkr07bUB?usp=sharing)
- [Gender Model](https://drive.google.com/file/d/1Vdin7mJ3XmA1NwDAkNKBJChBKpMueHGu/view?usp=sharing)

## Installation

```bash
pip install tensorflow opencv-python cvlib numpy pandas scikit-learn matplotlib
```

## Usage

### Training Models

1. **Age Model:** Run [age-train.ipynb](age-train.ipynb)
   - Update `BASE_DIR` to your UTKFace dataset path
   - Execute all cells to train and save the model

2. **Gender Model:** Run [Gender-train.ipynb](Gender-train.ipynb)
   - Update dataset path to your gender dataset
   - Execute all cells to train and save the model

### Real-time Inference

Run [inference age-gender.ipynb](inference%20age-gender.ipynb):

```python
# Ensure model files are in the working directory
# Press 'Q' to quit the webcam window
```

The system will:

1. Initialize webcam
2. Detect faces using cvlib
3. Predict age group and gender
4. Display results on video feed

## Project Structure

```text
age-gender-cnn/
├── age-train.ipynb              # Age model training
├── Gender-train.ipynb           # Gender model training
├── inference age-gender.ipynb   # Real-time detection
└── README.md                    # Documentation
```

## Results

The models achieved competitive performance in the competition, with effective generalization on real-world webcam data. Training visualizations and metrics are available in the respective notebooks.

## Competition Recognition

**Event:** MegaMind Tech AI Contest
**Achievement:** 2nd Runner-up
**Media Coverage:**

- [The Daily Star](https://www.thedailystar.net/campus/campus/news/megamind-tech-hosts-ai-contest-3378996)
- [Prothom Alo](https://www.prothomalo.com/technology/tf3jyj9e3w)

## License

This project is available for educational and research purposes.
