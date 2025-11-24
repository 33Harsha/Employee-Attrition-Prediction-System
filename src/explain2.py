import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

# Load data
data = np.load("src/processed/train_test_data.npz", allow_pickle=True)
X_test = data["X_test"]
y_test = data["y_test"]
feature_names = list(data["columns"])

model = joblib.load("src/processed/best_model.joblib")

print("Model Loaded:", type(model))

# ===========================================================
# 1. PERMUTATION IMPORTANCE (works fine)
# ===========================================================
perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
importances = perm.importances_mean
indices = np.argsort(importances)[::-1]

# Save global importance plot
plt.figure(figsize=(10,6))
plt.bar(range(10), importances[indices][:10])
plt.xticks(range(10), [feature_names[i] for i in indices[:10]], rotation=45, ha="right")
plt.title("Top 10 Feature Importance (Permutation Importance)")
plt.tight_layout()
plt.savefig("src/processed/permutation_importance.png", dpi=150)
plt.close()

print("Saved permutation importance plot.")

# ===========================================================
# 2. PARTIAL DEPENDENCE PLOTS (ONLY NUMERIC FEATURES)
# ===========================================================
numeric_features = [
    "Age",
    "MonthlyIncome",
    "DistanceFromHome",
    "TotalWorkingYears",
    "YearsAtCompany"
]

# Convert numeric names into their actual column indices
feature_indices = [feature_names.index(f) for f in numeric_features]

fig, ax = plt.subplots(figsize=(10,6))
PartialDependenceDisplay.from_estimator(
    model, X_test, feature_indices, feature_names=feature_names, ax=ax
)

plt.tight_layout()
plt.savefig("src/processed/pdp_numeric.png", dpi=150)
plt.close()

print("Saved PDP plot for numeric features.")

# ===========================================================
# DONE
# ===========================================================
print("\nExplainability complete!")
print("Generated files:")
print(" - permutation_importance.png")
print(" - pdp_numeric.png")
