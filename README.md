🛡️ Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions.
Includes a trained ML model, preprocessing pipeline, and a Streamlit app for real-time prediction.

📌 Overview

This project builds a classification model to identify fraud based on transaction features.
It includes:

Data preprocessing & feature scaling

Handling imbalance using SMOTE

Model training and evaluation

A Streamlit interface for user-friendly prediction

Saved model + scaler files using joblib

📦 Project Structure
app.py                # Streamlit app  
frauddetection.py     # Model training script  
fraud_model.joblib    # Saved ML model  
scaler.joblib         # StandardScaler object  
requirements.txt  
README.md

⚙️ Tech Used

Python, Pandas, NumPy

Scikit-Learn

SMOTE (imbalanced-learn)

Joblib

Streamlit

▶️ How to Run
pip install -r requirements.txt
streamlit run app.py

📊 Model Highlights

Uses StandardScaler for scaling

Balanced dataset using SMOTE

Evaluated using Accuracy, Precision, Recall, F1-score, ROC Curve

Final model saved for deployment

🎯 Result

A working fraud detection system capable of predicting whether a transaction is fraudulent or legitimate through an interactive web interface.
