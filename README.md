🚀 Employee Attrition Prediction System using Explainable AI (XAI)

This project predicts whether an employee is likely to leave the company using machine learning and explains why using Explainable AI (XAI). It uses the IBM HR Analytics Employee Attrition Dataset and applies a complete ML pipeline including preprocessing, model training, evaluation, and explainability. The system helps HR teams understand attrition risks and the factors driving employee turnover.

📌 Project Overview

The aim of this project is to build a transparent, interpretable HR analytics model that predicts employee attrition and highlights the most important features influencing the outcome. Multiple ML algorithms were trained — Logistic Regression, Random Forest, and XGBoost — and Logistic Regression was selected as the best model based on ROC-AUC performance.

Since SHAP does not support Python 3.12, explainability is implemented using Permutation Importance, Partial Dependence Plots (PDP), and ELI5 local explanations, which provide both global and individual-level insights.

🧠 Features of the Project
✔ Machine Learning

Fully processed dataset

Categorical encoding & scaling

Class imbalance handled using SMOTE

Trained 3 ML models and selected best one

Saved model using joblib

✔ Explainable AI (XAI)

Global Feature Importance

Partial Dependence Plots

Local employee prediction explanation

Helps HR understand why an employee may leave

✔ Clean Project Structure

/data for dataset

/src for all scripts

/processed for models, scaler, plots

📂 Project Structure
Machine_Learning_Assignment/
│
├── data/
│   └── IBM_HR_attrition.csv
│
├── src/
│   ├── preprocessing.py
│   ├── train_models.py
│   ├── explain2.py
│   └── processed/
│       ├── scaler.joblib
│       ├── best_model.joblib
│       ├── train_test_data.npz
│       ├── permutation_importance.png
│       └── pdp_numeric.png
│
└── README.md

⚙️ How to Run This Project
1️⃣ Install Required Libraries
pip install numpy==1.26.4
pip install scikit-learn
pip install imbalanced-learn
pip install xgboost
pip install matplotlib
pip install eli5

2️⃣ Run Preprocessing
python src/preprocessing.py

3️⃣ Train All Models
python src/train_models.py

4️⃣ Generate Explainability Outputs
python src/explain2.py

📊 Model Performance Summary
Model	Accuracy	ROC-AUC	Notes
Logistic Regression	85.7%	0.816 (Best)	Selected model
Random Forest	84.35%	0.803	Lower recall
XGBoost	87.75%	0.804	High precision

👉 Final Model Selected: Logistic Regression

🔍 Key Explainability Outputs
1. Global Feature Importance

Using Permutation Importance
→ Shows the most influential features like Overtime, MonthlyIncome, TotalWorkingYears, JobSatisfaction

2. Partial Dependence Plots (PDP)

For numeric features like:

Age

Monthly Income

Distance From Home

Total Working Years

Years at Company

→ Shows how each feature impacts attrition probability

3. Local Explanation (ELI5)

Explains prediction for a single employee
→ Helps HR understand why that person is at risk

🎯 Insights from the Model

Employees with high overtime, low job satisfaction, and low income show higher attrition risk.

Longer tenure with same manager reduces attrition risk.

Environmental & job satisfaction are important psychological factors.

Salary, workload, and career progression strongly influence decisions.

🧾 Conclusion

This project successfully predicts employee attrition and provides clear explanations for HR teams. The model offers strong accuracy and transparency, making it suitable for real-world decision-making. XAI ensures trust by revealing the reasons behind predictions.

🌱 Future Enhancements

Deploy as a Streamlit or Flask web app

Add SHAP explainability once Python 3.12 is fully supported

Integrate real-life HR datasets

Build a Retention Recommendation Engine

Create interactive dashboards

📚 References

Scikit-learn Documentation

IBM HR Analytics Dataset

Imbalanced-Learn (SMOTE)

Matplotlib & ELI5

Python Machine Learning ecosystem