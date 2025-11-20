import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler   # FAST alternative to SMOTE

# ---------------------------------------------
# LOAD DATA
# ---------------------------------------------
print("⏳ Loading dataset...")
data = pd.read_csv(r"C:\Projects\credit_card_fraud_detection\data\creditcard.csv")
print("Dataset loaded:", data.shape)

# ---------------------------------------------
# EDA
# ---------------------------------------------
print("\nClass distribution:")
print(data["Class"].value_counts())

sns.countplot(x=data["Class"])
plt.title("Class Distribution")
plt.show()

# ---------------------------------------------
# TRAIN-TEST SPLIT
# ---------------------------------------------
X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# ---------------------------------------------
# SCALING
# ---------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------
# FAST OVERSAMPLING (instead of SMOTE)
# ---------------------------------------------
print("🔄 Balancing dataset (Fast Oversampling)...")

ros = RandomOverSampler(random_state=42)
X_res, y_res = ros.fit_resample(X_train_scaled, y_train)

print("Balanced Classes:\n", pd.Series(y_res).value_counts())

# ---------------------------------------------
# LOGISTIC REGRESSION
# ---------------------------------------------
print("\n⏳ Training Logistic Regression...")
log_model = LogisticRegression(max_iter=200, n_jobs=-1)
log_model.fit(X_res, y_res)

y_pred_log = log_model.predict(X_test_scaled)

print("\n🔍 Logistic Regression Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print(classification_report(y_test, y_pred_log))

sns.heatmap(confusion_matrix(y_test, y_pred_log),
            annot=True, fmt="d", cmap="Greens")
plt.title("Logistic Regression Confusion Matrix")
plt.show()

# ROC for Logistic Regression
fpr_log, tpr_log, _ = roc_curve(y_test, log_model.predict_proba(X_test_scaled)[:,1])
plt.plot(fpr_log, tpr_log, label="Logistic Regression")
plt.legend()
plt.title("ROC Curve - Logistic Regression")
plt.show()

# ---------------------------------------------
# RANDOM FOREST
# ---------------------------------------------
print("\n⏳ Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=50,       # faster than 100
    n_jobs=-1,
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)

y_pred_rf = rf_model.predict(X_test_scaled)

print("\n🌲 Random Forest Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

sns.heatmap(confusion_matrix(y_test, y_pred_rf),
            annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.show()

# ROC for Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_model.predict_proba(X_test_scaled)[:,1])
plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.legend()
plt.title("ROC Curve - Random Forest")
plt.show()

# ---------------------------------------------
# COMPARISON
# ---------------------------------------------
print("\n📊 Model Comparison:")
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_log))
print("Random Forest Accuracy:     ", accuracy_score(y_test, y_pred_rf))

plt.plot(fpr_log, tpr_log, label="Logistic Regression")
plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.legend()
plt.title("ROC Curve Comparison")
plt.show()
