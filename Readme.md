Credit Card Fraud Detection

This project detects fraudulent credit card transactions using Machine Learning (Random Forest & Logistic Regression).

📌 Dataset

We use the Credit Card Fraud Detection dataset (from Kaggle). It contains transactions with a Class column:

0 → Legitimate transaction

1 → Fraudulent transaction

⚙️ Setup Instructions
1. Clone / Download the Project
git clone https://github.com/yourusername/credit_card_fraud_detection.git
cd credit_card_fraud_detection

2. Install Dependencies
pip install -r requirements.txt

3. Add Dataset

Place your dataset in the data/ folder. Example:

data/creditcard.csv

4. Run the Project
python fraud_detection.py

📊 Output

Model accuracy and classification report

Confusion Matrix

Class distribution plot

🔮 Future Improvements

Try different ML models (XGBoost, SVM, Neural Networks).

Use SMOTE to handle class imbalance.

Build a web app (Streamlit/Flask) for real-time prediction.