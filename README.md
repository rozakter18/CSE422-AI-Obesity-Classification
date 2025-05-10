# CSE422 Artificial Intelligence — Obesity-Related Classification

A machine-learning project developed for the **CSE422 Artificial Intelligence** course. The project explores an obesity-related dataset, performs preprocessing and exploratory analysis, and compares several supervised and unsupervised learning methods.

## Project Report

The complete methodology, dataset analysis, preprocessing steps, model training, evaluation, results, and conclusion are available in the project report.

[Read the complete project report](docs/CSE422_Obesity_Classification_Project_Report.pdf)

## Project Overview

The workflow includes:

- Missing-value analysis and imputation
- Numerical and categorical feature analysis
- Label encoding and one-hot encoding
- Min-Max feature scaling
- Stratified train-test splitting
- Exploratory data visualization
- Supervised classification
- K-Means clustering
- Neural-network training
- Model comparison using multiple evaluation metrics

## Models Used

### Supervised Learning

- K-Nearest Neighbors
- Decision Tree
- Logistic Regression
- Gaussian Naive Bayes
- Feed-Forward Neural Network

### Unsupervised Learning

- K-Means clustering
- PCA-based cluster visualization

## Dataset

The project uses an obesity-related dataset containing demographic, lifestyle, physical, and behavioral features.

Examples include:

- Age
- Height
- Weight
- Gender
- Water consumption
- Physical activity
- Eating habits
- Transportation method
- Family history of overweight

The supplied implementation treats `family_history_with_overweight` as the binary target variable.

## Preprocessing

The preprocessing pipeline includes:

1. Missing-value handling using most-frequent-value imputation
2. Separation of numerical and categorical variables
3. One-hot encoding for multi-category variables
4. Label encoding for selected binary variables
5. Min-Max scaling of numerical features
6. Stratified 70/30 train-test splitting

## Evaluation

The models are compared using:

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix
- ROC curve
- Area Under the ROC Curve

## Repository Structure

```text
CSE422-AI-Obesity-Classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── Updated_Obesity_Dataset.csv
│
├── docs/
│   └── CSE422_Obesity_Classification_Project_Report.pdf
│
├── src/
│   ├── cse422_project_obesity_original.py
│   └── run_project.py
│
└── outputs/
    └── .gitkeep
```

## File Descriptions

### `src/cse422_project_obesity_original.py`

The original Google Colab-exported implementation containing preprocessing, visualization, model training, clustering, and evaluation.

### `src/run_project.py`

A local-friendly version of the workflow that accepts the dataset path as a command-line argument and saves generated results in the `outputs/` directory.

### `data/Updated_Obesity_Dataset.csv`

The dataset used for analysis, training, and evaluation.

### `docs/CSE422_Obesity_Classification_Project_Report.pdf`

The completed project report containing the full academic discussion and results.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/rozakter18/CSE422-AI-Obesity-Classification.git
cd CSE422-AI-Obesity-Classification
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Run the complete workflow:

```bash
python src/run_project.py --data data/Updated_Obesity_Dataset.csv --output-dir outputs
```

Run without the TensorFlow neural network:

```bash
python src/run_project.py --data data/Updated_Obesity_Dataset.csv --output-dir outputs --skip-neural-network
```

## Course Information

- **Course:** CSE422 — Artificial Intelligence
- **Project type:** Machine-Learning Lab Project
- **Institution:** BRAC University

## Note

The original implementation was developed in Google Colab and uses a Google Drive dataset path. Update that path before running the original exported script outside Colab. The local `run_project.py` file is provided for easier reproducibility.
