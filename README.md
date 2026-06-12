# ML Pipeline for Breast Cancer Diagnosis

<p align="center">
  <strong>Simple supervised Machine Learning pipeline for breast cancer diagnosis classification.</strong><br>
  scikit-learn dataset · preprocessing · model comparison · GridSearchCV · evaluation · model persistence
</p>

<p align="center">
  <img alt="Project status" src="https://img.shields.io/badge/status-learning%20project-blue">
  <img alt="Python" src="https://img.shields.io/badge/Python-ML%20Pipeline-green">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-Breast%20Cancer-purple">
  <img alt="Models" src="https://img.shields.io/badge/Models-LogReg%20%7C%20RF%20%7C%20Boosting-orange">
</p>

---

## Overview

This project is a simple Machine Learning pipeline for binary classification on the Breast Cancer dataset from scikit-learn.

The goal is to classify tumors as malignant or benign using numerical diagnostic features.

This is one of my early Machine Learning projects. It is not positioned as a large production system, but as a clean learning project showing the fundamentals of a structured ML workflow.

```text
Load dataset
  ↓
Train / test split
  ↓
Preprocessing
  ↓
Model comparison
  ↓
GridSearchCV tuning
  ↓
Evaluation
  ↓
Best model persistence
```

---

## Dataset

The project uses the built-in scikit-learn Breast Cancer dataset:

```python
from sklearn.datasets import load_breast_cancer
```

The data is converted into a pandas DataFrame, with the target column added manually.

---

## Pipeline

The pipeline includes:

- data loading;
- stratified train/test split;
- feature scaling with `StandardScaler`;
- model comparison;
- hyperparameter tuning with `GridSearchCV`;
- classification report;
- best model selection;
- model saving with `joblib`.

---

## Models Compared

The project compares several classification models:

- Logistic Regression;
- Random Forest Classifier;
- Gradient Boosting Classifier;
- HistGradientBoosting Classifier.

Each model is trained inside a scikit-learn pipeline with preprocessing and tuned using cross-validation.

---

## Evaluation

Each trained model is evaluated on the test set using:

- accuracy;
- classification report;
- precision;
- recall;
- F1-score.

The best model is selected based on test accuracy and saved as:

```text
best_model.pkl
```

---

## Project Structure

```text
ml-breast-cancer-diagnosis/
  main.py
  requirements.txt
  best_model.pkl

  src/
    models/
      model.py
      training.py
      evaluation.py

    pipeline/
      data_ingestion.py
      preprocessing.py
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/remy-rm511/ml-breast-cancer-diagnosis.git
cd ml-breast-cancer-diagnosis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Project

```bash
python main.py
```

This will:

- load the dataset;
- split the data;
- train several models;
- tune hyperparameters;
- evaluate each model;
- select the best model;
- save the best model as `best_model.pkl`.

---

## What This Project Demonstrates

This project demonstrates:

- basic supervised Machine Learning;
- classification workflow;
- scikit-learn pipelines;
- preprocessing with `StandardScaler`;
- model comparison;
- hyperparameter tuning;
- evaluation with classification metrics;
- saving a trained model with joblib;
- clean project structure for a beginner ML pipeline.

---

## Current Limitations

This is a learning project, so it is intentionally simple.

Possible improvements:

- add a README with actual model results after running;
- add confusion matrix visualization;
- add ROC AUC;
- add cross-validation summary table;
- add a small prediction script;
- add a Streamlit demo;
- add unit tests.

---

## Author

**Rémy MEYER**  
Python developer oriented toward AI / Machine Learning, building end-to-end applied ML and SaaS products.
