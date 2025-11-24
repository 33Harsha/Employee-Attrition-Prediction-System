# ==========================================
# STEP 3 — EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Make plots look clean
plt.style.use('seaborn-v0_8')
sns.set_palette("Set2")

# ---------------------------
# Load the dataset
# ---------------------------
df = pd.read_csv("data/IBM_HR_attrition.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# ---------------------------
# View first 5 rows
# ---------------------------
print("\nFirst 5 rows:")
print(df.head())


# ---------------------------
# Column Information
# ---------------------------
print("\nDataset Info:")
df.info()

# ---------------------------
# Missing Values
# ---------------------------
print("\nMissing values per column:")
print(df.isnull().sum())

# ---------------------------
# Target Variable Distribution
# ---------------------------
print("\nAttrition Distribution:")
print(df['Attrition'].value_counts())
print("\nAttrition Percentage:")
print(df['Attrition'].value_counts(normalize=True) * 100)

# Plot target imbalance
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x='Attrition')
plt.title("Attrition Count (Imbalance Check)")
plt.show()

# ---------------------------
# Categorical Feature Summary
# ---------------------------
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print("\nCategorical Columns:", cat_cols)

for col in cat_cols:
    print(f"\nTop categories in {col}:")
    print(df[col].value_counts().head())

# ---------------------------
# Numerical Feature Summary
# ---------------------------
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("\nNumerical Columns:", num_cols)

print("\nSummary statistics:")
print(df.describe().T)

# ---------------------------
# Correlation Heatmap
# ---------------------------
plt.figure(figsize=(14, 10))
sns.heatmap(df[num_cols].corr(), cmap='coolwarm', annot=False)
plt.title("Correlation Heatmap")
plt.show()

# ---------------------------
# Example: Attrition by Job Role
# ---------------------------
plt.figure(figsize=(12, 5))
attr_rate = (df[df.Attrition == "Yes"].groupby("JobRole").size() /
              df.groupby("JobRole").size()).sort_values(ascending=False)

attr_rate.plot(kind='bar')
plt.title("Attrition Rate by Job Role")
plt.ylabel("Attrition Rate")
plt.xticks(rotation=45)
plt.show()

# ---------------------------
# Example: Monthly Income Distribution
# ---------------------------
plt.figure(figsize=(6, 4))
sns.histplot(df['MonthlyIncome'], bins=30, kde=True)
plt.title("Monthly Income Distribution")
plt.show()

# ---------------------------
# Example: Attrition vs Monthly Income
# ---------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x='Attrition', y='MonthlyIncome')
plt.title("Monthly Income vs Attrition")
plt.show()
