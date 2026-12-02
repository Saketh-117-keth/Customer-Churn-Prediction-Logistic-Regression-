# Customer Churn Prediction (Logistic Regression)

This project predicts whether a customer will **leave** (churn) or **stay**, using logistic regression.

## What is in this folder

- `churn.csv` - the data. 1,000 customers with these columns: `customer_id`, `tenure_months`, `monthly_charges`, `support_calls`, `contract`, `churned`.
- `train_churn_model.py` - the main code. Run this to train and test the model.
- `churn_dashboard.html` - a small demo page you can open in a browser to play with the data. It is an extra. The real work is in the Python script.

## About the data

- 1,000 customers, no missing values.
- 37.4% of customers churned (374 left, 626 stayed).
- `contract` is either "Month-to-month" or "One year".

## What the code does

1. Removes `customer_id` (it is just a label, not useful for prediction).
2. Converts `contract` into numbers (one-hot encoding).
3. Splits the data: 80% for training, 20% for final testing. The split keeps the same churn ratio in both parts.
4. Scales the numbers with `StandardScaler` and trains a logistic regression model. Both steps are inside one `Pipeline`, so the test data never leaks into training.
5. Checks the model using 5-fold cross-validation on the training data only.
6. Compares the model with a simple baseline that always says "customer will not churn".
7. Chooses the decision threshold using cross-validation on the training data (not the test data).
8. Tests the final model once on the untouched test data.

## Results

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Baseline (always "no churn") | 0.626 | 0.000 | 0.500 |
| Logistic regression (cross-validation) | 0.845 | 0.766 | 0.915 |

On the final test data, the model gets **ROC-AUC 0.895**.

The baseline is right 62.6% of the time but never finds a single churner. That is why accuracy alone is not enough here.

## Choosing the threshold

By default, a model says "churn" when the probability is 50% or more. That misses many churners.

I assumed that **missing a customer who will leave is 5 times worse** than sending a retention offer to someone who would have stayed. With that cost, the best threshold is **0.10**.

On the test data at this threshold:

- Recall: **0.96** (it finds almost all customers who will leave)
- Precision: **0.585** (about 6 in 10 flagged customers really leave)

The 5-to-1 cost is my assumption. If your real costs are different, the best threshold will change.

## What affects churn

The numbers below show how much the odds of churn change when a feature goes up by 1 standard deviation (a typical step, not 1 unit).

- `support_calls`: odds go up about **5.1 times**. More support calls means a customer is much more likely to leave.
- `monthly_charges`: odds go up about **3.4 times**. Higher bills mean more churn.
- `tenure_months`: odds fall to about **0.2 times**. Customers who stay longer are much less likely to leave.
- `contract` (One year): odds fall to about **0.3 times**. One-year contracts churn less than month-to-month.

## Limits

- The data is clean and small. Real customer data is messier, so results may be lower in real life.
- Only logistic regression was used. Other models (decision tree, random forest) are not tried here.
- Only 4 features are used.

## How to run

```bash
pip install numpy pandas scikit-learn
python train_churn_model.py
```

Keep `churn.csv` in the same folder as the script.
