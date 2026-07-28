# Task 4 - Classification with Logistic Regression

**Elevate Labs - AI & ML Internship**

A binary classifier that predicts whether a breast tumour is **malignant** or **benign**,
built with logistic regression and evaluated with a confusion matrix, precision/recall,
ROC-AUC and threshold tuning.

---

## Objective

Build a binary classifier using logistic regression, and understand how to evaluate a
classification model properly.

## Tools Used

Python · Scikit-learn · Pandas · Matplotlib · Seaborn

---

## Dataset

Breast Cancer Wisconsin dataset - 569 patients, 30 numeric measurements each.

**Target = `diagnosis`** - M (malignant / cancer) = **1**, B (benign / safe) = **0**.
Class balance: 357 benign, 212 malignant.

Two columns were removed during preprocessing:
- `id` - a patient number with no predictive value.
- `Unnamed: 32` - an empty junk column present in the raw CSV.

---

## What I Did

### 1. Preprocess
Dropped `id` and `Unnamed: 32`, and mapped the target `diagnosis` from text to numbers
(M = 1, B = 0). Malignant is encoded as 1 because it is the "positive" case we most want
to catch.

### 2. Train / test split
Split 80% train / 20% test with `random_state=42` and `stratify=y`, so both sets keep the
same malignant-to-benign ratio.

### 3. Standardize features
Used `StandardScaler` to rescale every feature to mean 0, std 1 - necessary because the
measurements are on very different scales. The scaler was **fit on the training data only**
and then applied to the test data, to avoid leaking test information into training.

### 4. Fit the model
Trained `LogisticRegression(max_iter=5000)` on the scaled training data, and produced both
hard predictions (`y_pred`) and malignancy probabilities (`y_proba`).

### 5. Confusion matrix

![Confusion matrix](images/confusion_matrix.png)

The **false negative** cell - a malignant tumour predicted benign - is the most dangerous
error in cancer detection, so it gets special attention.

### 6. Precision, recall, ROC-AUC
- **Precision (malignant):** ~0.97 - of the tumours flagged malignant, how many really were.
- **Recall (malignant):** ~0.93 - of all real malignant tumours, how many were caught.
- **ROC-AUC:** ~0.996 - computed from the probabilities, not the hard predictions.

### 7. ROC curve

![ROC curve](images/roc_curve.png)

The curve hugs the top-left corner (AUC ~0.996), far above the random-guessing diagonal.

### 8. Sigmoid function + threshold tuning

The sigmoid is the S-curve that converts the model's raw score into a 0–1 probability:

![Sigmoid](images/sigmoid.png)

The default 0.5 threshold is a choice, not a law. Lowering it trades precision for recall:

| Threshold | Precision | Recall |
|---|---|---|
| 0.5 | 0.975 | 0.929 |
| 0.3 | 0.976 | 0.976 |

Lowering the threshold to 0.3 caught **more malignant cases (recall 0.93 → 0.98)** at almost
no precision cost. For cancer screening this is the right trade - a false alarm costs one
extra biopsy, but a missed cancer can cost a life.

---

## Results Summary

| Metric | Value |
|---|---|
| Accuracy | ~0.96 |
| Precision (malignant) | ~0.97 |
| Recall (malignant) | ~0.93 |
| ROC-AUC | ~0.996 |

---

## Files in this repository

```
├── logistic_regression.ipynb   # Jupyter notebook - full workflow with outputs
├── logistic_regression.py      # same workflow as a runnable script
├── data.csv                    # dataset
├── images/                     # generated plots
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── sigmoid.png
└── README.md
```

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python logistic_regression.py
```

Or open `logistic_regression.ipynb` in Jupyter Notebook / Google Colab and run all cells.

---

## What I Learned

- How logistic regression differs from linear regression - it predicts a probability via the
  sigmoid, then thresholds it into a class
- Why features must be standardized, and why the scaler is fit on training data only
- How to read a confusion matrix, and why false negatives matter most in medical screening
- The difference between precision and recall, and how ROC-AUC summarises performance across
  all thresholds
- That the decision threshold is tunable, and how lowering it trades precision for recall to
  suit the cost of each type of error