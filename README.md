# Customer Churn Prediction using PyTorch

A complete end-to-end Deep Learning project that predicts whether a telecom customer is likely to churn using a fully connected Artificial Neural Network (ANN) built with **PyTorch**.

This project covers the complete machine learning pipeline, including data preprocessing, feature engineering, model training, evaluation, early stopping, model checkpointing, and inference.

---

## Project Overview

Customer churn prediction helps telecom companies identify customers who are likely to discontinue their services. Detecting potential churners enables companies to take proactive retention measures, reducing revenue loss and improving customer satisfaction.

This project uses the **Telco Customer Churn Dataset** from Kaggle and implements a binary classification model using PyTorch.

---

## Dataset

**Dataset:** Telco Customer Churn Dataset

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Target Variable

* **Churn**

  * Yes → Customer will churn
  * No → Customer will not churn

---

## Features

* Customer demographics
* Service subscriptions
* Contract information
* Internet services
* Billing information
* Monthly charges
* Total charges
* Tenure

---

# Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   └── CustomerData.csv
│
├── models/
│   ├── customer_churn_model.pth
│   └── preprocessor.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── results/
│   ├── confusion_matrix.png
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   └── roc_curve.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Tech Stack

* Python
* PyTorch
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Joblib

---

# Data Preprocessing

The following preprocessing steps were performed before training the model:

* Removed unnecessary columns
* Removed duplicate records
* Converted `TotalCharges` to numeric
* Handled missing values
* One-Hot Encoding for categorical features
* Standard Scaling for numerical features
* Label Encoding for target variable
* Train-Test Split
* PyTorch Tensor Conversion
* Custom Dataset & DataLoader

---

# Model Architecture

```
Input Features (45)
        │
        ▼
  Linear (45 → 64)
        │
   BatchNorm1d
        │
       ELU
        │
        ▼
  Linear (64 → 32)
        │
       ELU
        │
        ▼
Linear (32 → 1)
```

---

# Training Details

* Optimizer: Adam
* Loss Function: BCEWithLogitsLoss
* Learning Rate: 0.001
* Batch Size: 128
* Epochs: 25
* Early Stopping
* Best Model Checkpoint Saving
* GPU Support (CUDA)

---

# Handling Class Imbalance

The Telco Customer Churn dataset is imbalanced.

To improve the model's ability to identify churning customers, the project uses:

* `pos_weight` in `BCEWithLogitsLoss`

This significantly improves Recall and F1 Score without changing the model architecture.

---

# Evaluation Metrics

The model is evaluated using multiple classification metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Training Loss
* Validation Loss

---

# Final Model Performance

| Metric    | Score      |
| --------- | ---------- |
| Accuracy  | **75.82%** |
| Precision | **53.08%** |
| Recall    | **74.39%** |
| F1 Score  | **61.95%** |
| ROC-AUC   | **84.42%** |

> Note: The model is optimized for improved Recall, making it more effective at identifying customers who are likely to churn.

---

# Features Implemented

* Data Cleaning
* Feature Engineering
* One-Hot Encoding
* Standard Scaling
* Custom PyTorch Dataset
* DataLoader
* Neural Network using PyTorch
* Batch Normalization
* LeakyReLU Activation
* GPU Support
* Binary Classification
* Early Stopping
* Best Model Saving
* Validation Pipeline
* Model Evaluation
* Class Imbalance Handling
* Loss Tracking

---

# How to Run

### Clone the repository

```bash
git clone https://github.com/your-username/Customer-Churn-Prediction.git
```

---

### Install dependencies

```bash
pip install -r requirements.txt
```

---

### Train the model

```bash
python src/train.py
```

---

### Predict on new data

```bash
python src/predict.py
```

---

# Future Improvements

* Hyperparameter Optimization
* Learning Rate Scheduling
* Dropout Regularization
* Explainable AI (SHAP/LIME)
* Streamlit Web Application
* Docker Deployment
* REST API using FastAPI

---

# Learning Outcomes

This project demonstrates practical implementation of:

* End-to-End Deep Learning Pipeline
* Binary Classification using PyTorch
* Data Preprocessing
* Custom Dataset & DataLoader
* Neural Network Design
* Training & Validation Loops
* Model Evaluation
* Handling Imbalanced Datasets
* Early Stopping
* Model Checkpointing

---

# Author

**Saksham Gupta**

GitHub: https://github.com/sakshamengineer

---

## If you found this project useful, consider giving it a ⭐ on GitHub.
