🛡️ Credit Card Fraud Detection

Machine Learning + Streamlit | Real-time Fraud Prediction

A lightweight ML project that detects fraudulent credit card transactions using preprocessing, SMOTE balancing, and a trained model deployed through a Streamlit web app.

🚀 What’s Inside

🔍 ML Model trained on transaction data

⚖️ SMOTE to handle imbalance

📊 StandardScaler for feature scaling

💾 Saved model + scaler using joblib

🌐 Streamlit UI for live predictions

📁 Project Files
app.py               → Streamlit app
frauddetection.py    → Model training script
fraud_model.joblib   → Trained model
scaler.joblib        → Scaler for preprocessing
requirements.txt

▶️ Run the App
pip install -r requirements.txt
streamlit run app.py

🎯 Summary

A clean, fast, and interactive fraud detection system that predicts whether a transaction is Fraud or Not Fraud using a deployed ML model.
