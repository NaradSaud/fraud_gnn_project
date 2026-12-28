"""Use the best model on new transactions, as a company would do every night.

The Kaggle test files have no labels. That makes them perfect "new" transactions.
XGBoost makes the prediction, because it had the best result in the comparison.
"""
import logging
from datetime import UTC, datetime

import joblib
import pandas
from pymongo import ReplaceOne
from pymongo.errors import PyMongoError

from fraud_detection.common import settings
from fraud_detection.common.errors import (ConfigurationError, DataIngestionError,
                                           StageOrderError)
from fraud_detection.common.retry import retry
from fraud_detection.experiments.run_storage import load_model, load_result
from fraud_detection.ingestion.database import TEMPORARY_ERRORS, get_database
from fraud_detection.ingestion.load_csv_to_mongodb import ingest_file
from fraud_detection.ingestion.read_from_mongodb import read_collection
from fraud_detection.preparation.prepared_data import get_feature_preparation_file
from fraud_detection.preparation.transaction_table import join_and_sort

logger = logging.getLogger(__name__)

MODEL_NAME = "xgboost"
RANDOM_SEED = 42

NEW_TRANSACTIONS = "new_transactions"
NEW_IDENTITIES = "new_identities"
PREDICTIONS = "predictions"


def check_that_mongodb_is_used() -> None:
    if settings.DATA_SOURCE != "mongodb":
        raise ConfigurationError("This stage needs DATA_SOURCE=mongodb")


def ingest_new_transactions() -> None:
    """The stage "ingest-new": the same ingestion as before, other collections."""
    check_that_mongodb_is_used()
    ingest_file("test_transaction.csv", NEW_TRANSACTIONS, "transactions",
                row_limit=settings.QUICK_ROWS or None)
    ingest_file("test_identity.csv", NEW_IDENTITIES, "identities")


@retry(TEMPORARY_ERRORS)
def save_predictions(predictions: list[dict]) -> None:
    """Store one part of the predictions. Writing it twice does no damage."""
    operations = [
        ReplaceOne({"_id": prediction["_id"]}, prediction, upsert=True)
        for prediction in predictions]
    get_database()[PREDICTIONS].bulk_write(operations, ordered=False)


def create_predictions(transactions: pandas.DataFrame) -> pandas.DataFrame:
    """Prepare the features exactly as in training, then score."""
    preparation_file = get_feature_preparation_file()
    if not preparation_file.exists():
        raise StageOrderError("Prepare the training data first: python main.py prepare")

    # The saved object knows the columns, frequencies and medians of the training
    # period. Learning them again from the new data would be a mistake.
    feature_preparation = joblib.load(preparation_file)
    features = feature_preparation.create_features(transactions)

    model = load_model(MODEL_NAME, RANDOM_SEED)
    threshold = load_result(MODEL_NAME, RANDOM_SEED)["threshold"]
    scores = model.predict_proba(features)[:, 1]

    return pandas.DataFrame({
        "TransactionID": transactions["TransactionID"],
        "fraud_score": scores,
        "is_flagged": scores >= threshold,
    })


def predict_new_transactions() -> None:
    """The stage "predict": read from MongoDB, score, write back to MongoDB."""
    check_that_mongodb_is_used()
    transactions = join_and_sort(
        read_collection(NEW_TRANSACTIONS), read_collection(NEW_IDENTITIES))
    predictions = create_predictions(transactions)

    # Store who made the prediction and when. Months later, somebody will ask.
    documents = [
        {"_id": row["TransactionID"], "fraud_score": row["fraud_score"],
         "is_flagged": row["is_flagged"], "model": f"{MODEL_NAME}, seed {RANDOM_SEED}",
         "predicted_at": datetime.now(UTC)}
        for row in predictions.to_dict("records")]
    try:
        for part_start in range(0, len(documents), settings.ROWS_PER_DATABASE_BATCH):
            part_end = part_start + settings.ROWS_PER_DATABASE_BATCH
            save_predictions(documents[part_start:part_end])
    except PyMongoError as error:
        raise DataIngestionError(f"The predictions were not saved: {error}") from error

    logger.info("Scored %s transactions, %.2f%% are flagged as fraud",
                f"{len(predictions):,}", predictions["is_flagged"].mean() * 100)
