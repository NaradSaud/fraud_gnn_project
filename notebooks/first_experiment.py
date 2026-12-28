"""First experiment: does the whole idea work from start to end?

This file is a quick test. It is not part of the final program.
Install the packages first: pip install -r requirements.txt
"""
import pandas
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

NUMBER_OF_ROWS = 100_000

# Step 1: load a small part of the data.
# The file is already in time order, so the first rows are the oldest payments.
transactions = pandas.read_csv("data/train_transaction.csv", nrows=NUMBER_OF_ROWS)

# Step 2: split by time.
# The model learns from the past (80%) and is tested on the future (20%).
training_end = int(NUMBER_OF_ROWS * 0.80)
training_transactions = transactions.iloc[:training_end]
test_transactions = transactions.iloc[training_end:]

# Step 3: choose the input columns.
# The ID and the time are not real features, and isFraud is the answer itself.
columns_to_remove = ["TransactionID", "TransactionDT", "isFraud"]
number_columns = transactions.select_dtypes("number").columns
feature_columns = number_columns.difference(columns_to_remove)

# Step 4: train one model with default settings.
model = XGBClassifier(n_estimators=100, random_state=42)
model.fit(training_transactions[feature_columns], training_transactions["isFraud"])

# Step 5: measure the model on payments that it has never seen.
# predict_proba returns two columns: chance of genuine, chance of fraud.
# [:, 1] takes the second one.
fraud_scores = model.predict_proba(test_transactions[feature_columns])[:, 1]
precision_recall_auc = average_precision_score(
    test_transactions["isFraud"], fraud_scores)

# A model without any skill gets the fraud share as its PR-AUC.
print(f"PR-AUC of the model:      {precision_recall_auc:.3f}")
print(f"PR-AUC without any skill: {test_transactions['isFraud'].mean():.3f}")
