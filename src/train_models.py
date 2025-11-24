import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

# Load processed data
data = np.load("src/processed/train_test_data.npz", allow_pickle=True)
X_train = data["X_train"]
y_train = data["y_train"]
X_test = data["X_test"]
y_test = data["y_test"]
feature_names = data["columns"]

print("Loaded processed data!")
print("Train:", X_train.shape, "Test:", X_test.shape)

# Function to evaluate models
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    return acc, prec, rec, f1, auc


# -----------------------------------------
# 1. Logistic Regression
# -----------------------------------------
print("\nTraining Logistic Regression...")
log_reg = LogisticRegression(max_iter=2000)
log_reg.fit(X_train, y_train)
log_results = evaluate(log_reg, X_test, y_test)
print("Logistic Regression:", log_results)


# -----------------------------------------
# 2. Random Forest
# -----------------------------------------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=500, random_state=42)
rf.fit(X_train, y_train)
rf_results = evaluate(rf, X_test, y_test)
print("Random Forest:", rf_results)


# -----------------------------------------
# 3. XGBoost
# -----------------------------------------
print("\nTraining XGBoost...")
xgb = XGBClassifier(
    n_estimators=450,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42
)
xgb.fit(X_train, y_train)
xgb_results = evaluate(xgb, X_test, y_test)
print("XGBoost:", xgb_results)


# -----------------------------------------
# Save Best Model
# -----------------------------------------
models = {
    "log_reg": (log_reg, log_results),
    "rf": (rf, rf_results),
    "xgb": (xgb, xgb_results)
}

best_model_name = max(models, key=lambda name: models[name][1][4])  # maximize AUC
best_model = models[best_model_name][0]

print("\nBest model based on AUC:", best_model_name)
joblib.dump(best_model, "src/processed/best_model.joblib")
print("Saved best model -> src/processed/best_model.joblib")
