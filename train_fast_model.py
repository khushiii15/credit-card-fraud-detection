import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from joblib import dump
from imblearn.over_sampling import SMOTE

print("⏳ Loading dataset...")
data = pd.read_csv(r"C:\Projects\credit_card_fraud_detection\data\creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# SMOTE (fast)
sm = SMOTE(random_state=42, sampling_strategy=0.2)  
# 0.2 = makes minority class 20% of majority (much faster than full SMOTE)
X_res, y_res = sm.fit_resample(X_train_scaled, y_train)

print("After SMOTE:")
print(pd.Series(y_res).value_counts())

# Fast Random Forest
model = RandomForestClassifier(
    n_estimators=60,   # a bit stronger model
    max_depth=12,     # prevents slow training
    random_state=42,
    n_jobs=-1
)
model.fit(X_res, y_res)

# save for streamlit
dump(model, "fraud_model.joblib")
dump(scaler, "scaler.joblib")

print("🎉 Balanced Model saved successfully!")
