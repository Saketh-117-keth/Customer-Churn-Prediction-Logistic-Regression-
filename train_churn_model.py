"Churn model - improved: baseline, CV, threshold chosen without touching the test set."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
data = pd.read_csv(Path(__file__).with_name("churn.csv"))
X = pd.get_dummies(data.drop(columns=["customer_id", "churned"]), columns=["contract"], drop_first=True, dtype=int)
y = data["churned"]

# 1. Hold out a test set ONCE (stratified) and don't touch it until the very end
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# 2. Evaluate logistic regression with cross-validation on the TRAIN set only, next to a baseline
final = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=SEED))])
models = {"Baseline": DummyClassifier(strategy="most_frequent"), "Logistic Regression": final}
print("5-fold CV on training data:")
for name, m in models.items():
    r = cross_validate(m, X_train, y_train, cv=cv, scoring=["accuracy", "recall", "roc_auc"])
    print(f"  {name:20s} acc {r['test_accuracy'].mean():.3f}±{r['test_accuracy'].std():.3f} | "
          f"recall {r['test_recall'].mean():.3f} | AUC {r['test_roc_auc'].mean():.3f}±{r['test_roc_auc'].std():.3f}")

# 3. Choose the threshold from cross-validated probabilities (train data only), using a stated cost:
#    missing a churner costs COST_FN, a wasted retention offer costs COST_FP
COST_FN, COST_FP = 5, 1
cv_prob = cross_val_predict(final, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
thresholds = np.arange(0.05, 0.96, 0.05)
costs = []
for t in thresholds:
    tn, fp, fn, tp = confusion_matrix(y_train, cv_prob >= t).ravel()
    costs.append(fn * COST_FN + fp * COST_FP)
best_t = thresholds[int(np.argmin(costs))]
print(f"\nThreshold chosen via CV (FN cost {COST_FN}x FP cost): {best_t:.2f}")

# 4. Final evaluation on the untouched test set
final.fit(X_train, y_train)
prob = final.predict_proba(X_test)[:, 1]
pred = (prob >= best_t).astype(int)
print(f"\nTest ROC-AUC: {roc_auc_score(y_test, prob):.3f}")
print(f"Test precision: {precision_score(y_test, pred):.3f} | recall: {recall_score(y_test, pred):.3f}")
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

# 5. Coefficients: scaled features, so odds ratios are per +1 standard deviation (NOT per unit)
coefs = pd.Series(final.named_steps["clf"].coef_[0], index=X_train.columns)
print("\nOdds ratio per +1 SD of each feature:")
print(np.exp(coefs).round(2))

# 6. Sanity check: are the sample customers inside the training range?
print("\nTraining feature ranges:\n", X_train[["tenure_months", "monthly_charges", "support_calls"]].agg(["min", "max"]))
