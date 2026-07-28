"""
Task 4 - Classification with Logistic Regression
Elevate Labs AI & ML Internship
Dataset: data.csv  (569 breast-cancer patients, target = diagnosis M/B)

Builds a binary classifier that predicts whether a tumour is
malignant (M = 1) or benign (B = 0), and evaluates it with a
confusion matrix, precision/recall, ROC-AUC, and threshold tuning.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # save plots to file without a screen
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, roc_curve,
                             precision_score, recall_score)

sns.set_style("whitegrid")
os.makedirs("images", exist_ok=True)


# ======================================================================
# STEP 1 : LOAD AND PREPROCESS
# ======================================================================
print("=" * 60)
print("STEP 1: LOAD AND PREPROCESS")
print("=" * 60)

df = pd.read_csv("data.csv")

# Drop two useless columns:
#   id          -> just a patient number, no predictive value
#   Unnamed: 32 -> an empty junk column present in this CSV
df = df.drop(columns=["id", "Unnamed: 32"])

# Convert the target from text to numbers.
# M (malignant) = 1 because it is the "positive" case we care about catching.
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

print("\nShape:", df.shape)
print("Diagnosis counts (0 = benign, 1 = malignant):")
print(df["diagnosis"].value_counts())


# ======================================================================
# STEP 2 : SPLIT INTO FEATURES / TARGET, THEN TRAIN / TEST
# ======================================================================
print("\n" + "=" * 60)
print("STEP 2: TRAIN / TEST SPLIT")
print("=" * 60)

X = df.drop(columns=["diagnosis"])   # all measurements
y = df["diagnosis"]                  # the label

# stratify=y keeps the same malignant/benign ratio in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("\nTraining patients:", len(X_train))
print("Test patients    :", len(X_test))


# ======================================================================
# STEP 3 : STANDARDIZE THE FEATURES
# ======================================================================
print("\n" + "=" * 60)
print("STEP 3: STANDARDIZE FEATURES")
print("=" * 60)

# The features are on wildly different scales (area ~1000, smoothness ~0.1).
# Standardization rescales each to mean 0, std 1.
# IMPORTANT: fit the scaler on TRAIN only, then transform test with it.
# Fitting on test data would leak test information into training.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nFeatures standardized (scaler fit on training data only).")


# ======================================================================
# STEP 4 : FIT THE LOGISTIC REGRESSION MODEL
# ======================================================================
print("\n" + "=" * 60)
print("STEP 4: FIT LOGISTIC REGRESSION")
print("=" * 60)

model = LogisticRegression(max_iter=5000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)                  # hard 0/1 predictions
y_proba = model.predict_proba(X_test_scaled)[:, 1]     # probability of class 1

print("\nModel trained. First 10 predicted probabilities of malignancy:")
print(np.round(y_proba[:10], 3))


# ======================================================================
# STEP 5 : CONFUSION MATRIX
# ======================================================================
print("\n" + "=" * 60)
print("STEP 5: CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(y_test, y_pred)
print("\n", cm)
print("\nThe bottom-left cell = FALSE NEGATIVES = malignant tumours the")
print("model wrongly called benign. In cancer detection this is the")
print("most dangerous error.")

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=120)
plt.close()
print("Saved: images/confusion_matrix.png")


# ======================================================================
# STEP 6 : PRECISION, RECALL, ROC-AUC
# ======================================================================
print("\n" + "=" * 60)
print("STEP 6: PRECISION, RECALL, ROC-AUC")
print("=" * 60)

print("\n", classification_report(
    y_test, y_pred, target_names=["Benign", "Malignant"]))

auc = roc_auc_score(y_test, y_proba)      # NOTE: uses y_proba, not y_pred
print(f"ROC-AUC: {auc:.4f}")
print("\nPrecision = of those flagged malignant, how many really were.")
print("Recall    = of all real malignant cases, how many we caught.")


# ======================================================================
# STEP 7 : ROC CURVE
# ======================================================================
print("\n" + "=" * 60)
print("STEP 7: ROC CURVE")
print("=" * 60)

fpr, tpr, thresholds = roc_curve(y_test, y_proba)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color="#c44e52", linewidth=2, label=f"ROC (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random guessing")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("images/roc_curve.png", dpi=120)
plt.close()
print("Saved: images/roc_curve.png")


# ======================================================================
# STEP 8 : SIGMOID FUNCTION + THRESHOLD TUNING
# ======================================================================
print("\n" + "=" * 60)
print("STEP 8: SIGMOID FUNCTION + THRESHOLD TUNING")
print("=" * 60)

# --- Sigmoid: the S-curve that turns the model's raw score into a probability
x = np.linspace(-10, 10, 200)
sig = 1 / (1 + np.exp(-x))

plt.figure(figsize=(8, 5))
plt.plot(x, sig, color="#4c72b0", linewidth=2)
plt.axhline(0.5, color="red", linestyle="--", label="Default threshold = 0.5")
plt.xlabel("Model score (z)")
plt.ylabel("Probability")
plt.title("Sigmoid Function")
plt.legend()
plt.tight_layout()
plt.savefig("images/sigmoid.png", dpi=120)
plt.close()
print("Saved: images/sigmoid.png")

# --- Threshold tuning: default 0.5 vs a lower 0.3
y_pred_low = (y_proba >= 0.3).astype(int)

print("\nEffect of lowering the decision threshold:")
print(f"  @ 0.5  ->  precision = {precision_score(y_test, y_pred):.3f}   "
      f"recall = {recall_score(y_test, y_pred):.3f}")
print(f"  @ 0.3  ->  precision = {precision_score(y_test, y_pred_low):.3f}   "
      f"recall = {recall_score(y_test, y_pred_low):.3f}")
print("\nLowering the threshold catches MORE malignant cases (higher recall).")
print("For cancer we prefer this: a false alarm costs a biopsy, a missed")
print("cancer can cost a life.")

print("\n" + "=" * 60)
print("DONE - all plots saved to images/")
print("=" * 60)
