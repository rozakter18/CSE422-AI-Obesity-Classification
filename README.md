# CSE422 Artificial Intelligence — Obesity-Related Classification Project

## Overview

This repository contains a CSE422 Artificial Intelligence lab project focused on applying machine-learning techniques to an obesity-related dataset.

The project performs data cleaning, exploratory data analysis, feature encoding, scaling, supervised classification, unsupervised clustering, and model comparison. The original implementation was developed in Google Colab and compares multiple machine-learning algorithms on the same processed dataset.

> **Implementation note:** The current code uses `family_history_with_overweight` as the binary target variable. Therefore, the implemented task predicts whether a record indicates a family history of overweight. The dataset's `NObeyesdad` obesity-level column is retained as an encoded input feature in the original implementation.

---

## Project Objectives

The main objectives of this project are to:

- Explore numerical and categorical variables in an obesity-related dataset.
- Identify and handle missing values.
- Encode categorical variables for machine-learning models.
- Scale numerical features.
- Divide the data using a stratified train-test split.
- Train several supervised classification models.
- treat the problem as an unsupervised task using K-Means clustering.
- Compare models using accuracy, precision, recall, confusion matrices, ROC curves, and AUC scores.
- Train a feed-forward neural network using TensorFlow/Keras.

---

## Dataset Description

The included dataset contains **2,111 records** and **17 columns**.

### Numerical variables

- `Age`
- `Height`
- `Weight`
- `FCVC`
- `NCP`
- `CH2O`
- `FAF`
- `TUE`

### Categorical variables

- `Gender`
- `CALC`
- `FAVC`
- `SCC`
- `SMOKE`
- `family_history_with_overweight`
- `CAEC`
- `MTRANS`
- `NObeyesdad`

### Missing values in the supplied dataset

| Variable | Missing values |
|---|---:|
| `Gender` | 11 |
| `CH2O` | 21 |
| `family_history_with_overweight` | 21 |

The original implementation fills these missing values using the most frequent value of each variable.

### Target distribution before imputation

| Target value | Records |
|---|---:|
| `yes` | 1,706 |
| `no` | 384 |
| Missing | 21 |

This distribution shows that the binary target is imbalanced, with substantially more `yes` observations than `no` observations.

---

## Data Preprocessing

The preprocessing pipeline used in the project includes:

1. Renaming `family_history_with_overweight` to `overwight_hist` in the original code.
2. Filling missing values using mode imputation.
3. Separating numerical and categorical variables.
4. Applying one-hot encoding to categorical variables with multiple categories.
5. Applying label encoding to selected binary categorical variables.
6. Combining the encoded variables into one model-ready dataset.
7. Applying Min-Max scaling to numerical features.
8. Using a stratified 70/30 train-test split with `random_state=42`.

---

## Exploratory Data Analysis

The project includes:

- Summary statistics
- Missing-value inspection
- Histograms of numerical features
- Density plots of numerical features
- A correlation heatmap
- Count plots comparing categorical features with the target
- PCA-based visualization of K-Means clusters

---

## Models Implemented

### Supervised learning

- K-Nearest Neighbors
- Decision Tree
- Logistic Regression
- Gaussian Naive Bayes
- Feed-forward Neural Network

### Unsupervised learning

- K-Means clustering with two clusters
- Cluster-to-class mapping using the majority target class in each cluster
- PCA visualization of predicted clusters

---

## Neural Network Architecture

The original TensorFlow/Keras model contains:

```text
Input features
    ↓
Dense layer: 64 units, ReLU
    ↓
Dense layer: 32 units, ReLU
    ↓
Dense layer: 8 units, ReLU
    ↓
Dense layer: 8 units, Linear
    ↓
Output layer: 1 unit, Sigmoid
```

Training settings:

- Optimizer: Adam
- Loss: Binary cross-entropy
- Maximum epochs: 100
- Batch size: 64
- Validation split: 20%
- Early stopping patience: 5 epochs

---

## Model Evaluation

The project evaluates and compares the models using:

- Accuracy
- Precision
- Recall
- F1 score in the local reproducible script
- Confusion matrix
- ROC curve
- Area Under the ROC Curve

The local runner saves the generated metrics and visualizations in the `outputs/` directory.

---

## Repository Structure

```text
CSE422-Obesity-Risk-Classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── Updated_Obesity_Dataset.csv
│
├── src/
│   ├── cse422_project_obesity_original.py
│   └── run_project.py
│
└── outputs/
    └── .gitkeep
```

---

## Files

### `src/cse422_project_obesity_original.py`

The original Python file exported from Google Colab. It contains the initial preprocessing, visualization, training, clustering, and evaluation workflow.

Because this file was exported from Colab, it mounts Google Drive and uses an absolute Google Drive path for the dataset. Change the path before running it in another environment.

### `src/run_project.py`

A local-friendly and reproducible version of the workflow. It reads the dataset through a command-line argument and stores metrics and figures in `outputs/`.

### `data/Updated_Obesity_Dataset.csv`

The dataset used for preprocessing, model training, and evaluation.

## Project Report

The original project report is not included in the repository yet because the file is currently unavailable. It can be added later under:

```text
docs/CSE422_Obesity_Project_Report.pdf
```

After adding the report, commit and push it as a separate documentation update.

---

## Installation

Python **3.10 or 3.11** is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/CSE422-Obesity-Risk-Classification.git
cd CSE422-Obesity-Risk-Classification
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Project Locally

```bash
python src/run_project.py --data data/Updated_Obesity_Dataset.csv --output-dir outputs
```

To run without the TensorFlow neural network:

```bash
python src/run_project.py --data data/Updated_Obesity_Dataset.csv --output-dir outputs --skip-neural-network
```

After execution, the `outputs/` directory will contain model metrics and generated figures.

---

## Run the Original Colab-Exported Code

The original file contains:

```python
from google.colab import drive
drive.mount('/content/drive')
```

It also uses a Google Drive dataset path. Upload the dataset to that location or change the `path` variable before running the original file.

---

## Implementation Notes and Limitations

- The supplied dataset has an imbalanced binary target.
- The original code predicts `family_history_with_overweight`, not the multiclass `NObeyesdad` obesity level.
- The original K-Means result is converted to class labels through majority-class mapping.
- A hard K-Means label is not equivalent to a calibrated probability score.
- The original Python file is Colab-specific; `run_project.py` was added for local reproducibility.
- Results may vary slightly because neural-network training is stochastic.

---

## Project Timeline

- Originally completed: **May 10, 2025**
- Added to GitHub for academic archiving: **July 15, 2026**

The GitHub upload date is later because this previously completed academic project was archived online afterward.

---

## Course Information

- **Course:** CSE422 — Artificial Intelligence
- **Project Type:** Machine Learning Lab Project
- **Original completion date:** May 10, 2025

---

## Academic Note

This repository is maintained as an academic archive of a CSE422 Artificial Intelligence lab project. The code, dataset, guideline, and documentation are provided to demonstrate the completed machine-learning workflow and its implementation choices.
