import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os

# Paths
DATA_PATH = "data/IBM_HR_attrition.csv"
OUT_DIR = "src/processed"
os.makedirs(OUT_DIR, exist_ok=True)

# Load
df = pd.read_csv(DATA_PATH)
print("Loaded:", DATA_PATH)
print("Initial shape:", df.shape)

# -----------------------
# 1) Drop useless columns
# -----------------------
# These columns are either unique identifier or constant in this dataset
drop_cols = ["EmployeeNumber", "Over18", "StandardHours", "EmployeeCount"]
for c in drop_cols:
    if c in df.columns:
        df = df.drop(columns=c)

print("Shape after dropping id/constant columns:", df.shape)

# -----------------------
# 2) Target encoding
# -----------------------
df['Attrition_flag'] = df['Attrition'].map({'Yes': 1, 'No': 0})
df = df.drop(columns=['Attrition'])  # keep encoded version only

# -----------------------
# 3) Separate features / target
# -----------------------
y = df['Attrition_flag']
X = df.drop(columns=['Attrition_flag'])

# -----------------------
# 4) Categorical handling
# -----------------------
# Identify categorical columns (object dtype)
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print("Categorical cols:", cat_cols)
print("Numerical cols:", num_cols)

# One-hot encode categorical variables (drop_first to avoid dummy trap)
X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)
print("Shape after one-hot encoding:", X_encoded.shape)

# -----------------------
# 5) Train/test split (stratify)
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.20, random_state=42, stratify=y
)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
print("Train class distribution:\n", y_train.value_counts())
print("Test class distribution:\n", y_test.value_counts())

# -----------------------
# 6) Scale numeric features
# -----------------------
scaler = StandardScaler()
# scale only numeric columns that exist in encoded df
num_cols_after = [c for c in num_cols if c in X_encoded.columns]
print("Numeric columns to scale:", num_cols_after)

X_train[num_cols_after] = scaler.fit_transform(X_train[num_cols_after])
X_test[num_cols_after] = scaler.transform(X_test[num_cols_after])

# Save scaler
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))
print("Saved scaler to", os.path.join(OUT_DIR, "scaler.joblib"))

# -----------------------
# 7) Handle class imbalance with SMOTE (only on training set)
# -----------------------
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("After SMOTE -> Train shape:", X_train_res.shape)
print("After SMOTE -> Train class distribution:\n", y_train_res.value_counts())

# -----------------------
# 8) Save processed arrays for modeling
# -----------------------
np.savez_compressed(
    os.path.join(OUT_DIR, "train_test_data.npz"),
    X_train = X_train_res.values,
    y_train = y_train_res.values,
    X_test = X_test.values,
    y_test = y_test.values,
    columns = np.array(X_encoded.columns, dtype=object)
)
print("Saved processed data to", os.path.join(OUT_DIR, "train_test_data.npz"))

# Print final summary
print("\n==== PREPROCESSING COMPLETE ====")
print("Final feature count:", X_train_res.shape[1])
print("Train rows (after SMOTE):", X_train_res.shape[0])
print("Test rows:", X_test.shape[0])
