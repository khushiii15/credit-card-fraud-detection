import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

# ------------------------------
# Load trained model & scaler
# ------------------------------
model = load("fraud_model.joblib")
scaler = load("scaler.joblib")

# ------------------------------
# Streamlit App Layout
# ------------------------------
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("💳 Credit Card Fraud Detection Dashboard")

st.markdown("""
Upload a CSV file containing transactions (same structure as training data) to detect fraud.  
The predictions use a pre-trained Random Forest model.
""")

# ------------------------------
# File uploader
# ------------------------------
uploaded_file = st.file_uploader("📂 Upload CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### Dataset Preview")
    st.dataframe(data.head())

    # If dataset contains 'Class', separate features & labels
    if "Class" in data.columns:
        X_new = data.drop("Class", axis=1)
        y_true = data["Class"]
    else:
        X_new = data
        y_true = None

    # Scale features
    X_new_scaled = scaler.transform(X_new)

    # Predict
    y_pred = model.predict(X_new_scaled)
    y_pred_prob = model.predict_proba(X_new_scaled)[:, 1]

    data["Predicted_Class"] = y_pred
    st.write("### Predictions")
    st.dataframe(data.head(10))

    # Display fraud summary
    fraud_count = np.sum(y_pred)
    total = len(y_pred)
    st.metric("🕵️‍♀️ Detected Frauds", f"{fraud_count} / {total}")

    # If true labels exist, evaluate
    if y_true is not None:
        st.subheader("📊 Model Evaluation")
        acc = accuracy_score(y_true, y_pred)
        st.write(f"**Accuracy:** {acc:.4f}")

        st.text("Classification Report:\n" + classification_report(y_true, y_pred))

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        st.pyplot(plt)
