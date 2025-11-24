import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import accuracy_score
import eli5
from eli5.sklearn import PermutationImportance

# Load data & model
data = np.load("src/processed/train_test_data.npz", allow_pickle=True)
X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]
feature_names = data["columns"]

model = joblib.load("src/processed/best_model.joblib")

print("Model Loaded:", type(model))

# ============================================
# 1) PERMUTATION IMPORTANCE (GLOBAL)
# ============================================
perm = permutation_importance(
    model, X_test, y_test, n_repeats=20, random_state=42
)

importances = perm.importances_mean
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10,6))
plt.bar(range(10), importances[indices][:10])
plt.xticks(range(10), feature_names[indices][:10], rotation=45, ha="right")
plt.title("Top 10 Feature Importance (Permutation Importance)")
plt.tight_layout()
plt.savefig("src/processed/permutation_importance.png", dpi=150)
plt.close()

print("Saved permutation importance plot.")

# ============================================
# 2) PARTIAL DEPENDENCE PLOTS (PDP)
# ============================================

top_features = feature_names[indices][:3]  # top 3

fig, ax = plt.subplots(figsize=(10,6))
PartialDependenceDisplay.from_estimator(
    model, X_test, top_features, ax=ax
)
plt.tight_layout()
plt.savefig("src/processed/pdp_plot.png", dpi=150)
plt.close()

print("Saved PDP plot.")

# ============================================
# 3) LOCAL EXPLANATION USING ELI5
# ============================================

html = eli5.show_prediction(
    model, X_test[0], feature_names=feature_names.tolist()
)
with open("src/processed/local_explanation.html", "w") as f:
    f.write(html.data)

print("Saved local explanation (HTML).")
print("All explainability outputs saved in src/processed/")
