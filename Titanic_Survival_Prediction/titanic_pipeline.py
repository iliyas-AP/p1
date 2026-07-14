"""
Titanic Survival Prediction
============================
A complete beginner ML pipeline covering:
  - Missing value handling
  - Feature engineering
  - Label encoding
  - Logistic Regression / Decision Tree / Random Forest
  - Cross-validation comparison
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# 1. Load data
# -----------------------------
df = pd.read_csv("titanic.csv")
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# -----------------------------
# 2. Handle missing values
# -----------------------------
# Age: fill with median age *within each Title group* (more accurate than a global median)
df["Title"] = df["Name"].str.extract(r",\s*([^.]+)\.")
title_map = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
    "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare"
}
df["Title"] = df["Title"].replace(title_map)

df["Age"] = df.groupby("Title")["Age"].transform(lambda x: x.fillna(x.median()))
df["Age"] = df["Age"].fillna(df["Age"].median())  # safety net for any leftover NaNs

# Embarked: only 2 missing -> fill with the mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Fare: fill any missing with median
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Cabin: mostly missing (77%) -> turn into a binary "HasCabin" feature instead of dropping the info entirely
df["HasCabin"] = df["Cabin"].notnull().astype(int)

# -----------------------------
# 3. Feature engineering
# -----------------------------
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Bin Fare and Age into categories (helps tree models, reduces noise)
df["FareBin"] = pd.qcut(df["Fare"], 4, labels=False)
df["AgeBin"] = pd.cut(df["Age"], bins=[0, 12, 18, 35, 60, 100], labels=False)

# -----------------------------
# 4. Label Encoding
# -----------------------------
cat_cols = ["Sex", "Embarked", "Title"]
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# -----------------------------
# 5. Select features
# -----------------------------
features = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
    "Embarked", "Title", "HasCabin", "FamilySize", "IsAlone",
    "FareBin", "AgeBin"
]
X = df[features]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 6. Models + Cross Validation
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n=== 5-Fold Cross Validation (on training set) ===")
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"{name:22s}  mean={scores.mean():.4f}  std={scores.std():.4f}")

# -----------------------------
# 7. Fit on full training set, evaluate on held-out test set
# -----------------------------
print("\n=== Held-out Test Set Performance ===")
best_model = None
best_acc = 0
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\n{name}: accuracy = {acc:.4f}")
    print(classification_report(y_test, preds, target_names=["Died", "Survived"]))
    if acc > best_acc:
        best_acc = acc
        best_model = (name, model)

print(f"\nBest model on test set: {best_model[0]} ({best_acc:.4f})")

# -----------------------------
# 8. Feature importance (Random Forest)
# -----------------------------
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print("\n=== Random Forest Feature Importances ===")
print(importances)
