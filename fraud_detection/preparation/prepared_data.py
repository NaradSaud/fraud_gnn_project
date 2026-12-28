"""Everything the models need, collected in one object."""
import logging
from dataclasses import dataclass

import joblib
import numpy
import pandas

from fraud_detection.common import settings
from fraud_detection.preparation.feature_preparation import FeaturePreparation
from fraud_detection.preparation.time_split import TimePeriods, split_by_time
from fraud_detection.preparation.transaction_table import load_transactions

logger = logging.getLogger(__name__)

# Raw columns that later decide which transactions are linked in the graph
COLUMNS_FOR_LINKS = ["card1", "card2", "card3", "card5", "addr1", "P_emaildomain"]


@dataclass
class PreparedData:
    labels: numpy.ndarray                    # 1 = fraud, 0 = genuine
    periods: TimePeriods                     # row numbers of the three periods
    features: pandas.DataFrame               # for XGBoost: empty cells stay empty
    scaled_features: numpy.ndarray           # for the others: filled and scaled
    fraud_weight: float                      # genuine transactions per fraud
    transaction_times: numpy.ndarray         # seconds
    transaction_amounts: numpy.ndarray
    link_columns: pandas.DataFrame           # raw card and email columns


def get_feature_preparation_file():
    """The learned preparation gets its own file. New transactions need it later."""
    return settings.OUTPUT_FOLDER / "feature_preparation.joblib"


def build_prepared_data() -> PreparedData:
    transactions = load_transactions()
    periods = split_by_time(transactions)
    labels = transactions["isFraud"].to_numpy()

    # log the fraud share of each period, so a strange split is visible at once
    for period_name, rows in vars(periods).items():
        logger.info("%s: %s rows, %.2f%% fraud", period_name, f"{len(rows):,}",
                    labels[rows].mean() * 100)

    # learn from the training rows only, then prepare all rows with it
    feature_preparation = FeaturePreparation()
    feature_preparation.learn_from_training(transactions.iloc[periods.training_rows])
    features = feature_preparation.create_features(transactions)
    joblib.dump(feature_preparation, get_feature_preparation_file())

    # how many genuine transactions exist for one fraud, about 27.4
    training_labels = labels[periods.training_rows]
    fraud_weight = float((training_labels == 0).sum() / (training_labels == 1).sum())

    return PreparedData(
        labels=labels,
        periods=periods,
        features=features,
        scaled_features=feature_preparation.scale(features),
        fraud_weight=fraud_weight,
        transaction_times=transactions["TransactionDT"].to_numpy(),
        transaction_amounts=transactions["TransactionAmt"].to_numpy(),
        link_columns=transactions[COLUMNS_FOR_LINKS],
    )


def load_prepared_data() -> PreparedData:
    """Build the data once, then read it from disk in every later run."""
    saved_file = settings.OUTPUT_FOLDER / "prepared_data.joblib"
    if saved_file.exists():
        logger.info("Reading the prepared data from %s", saved_file)
        return joblib.load(saved_file)

    logger.info("Preparing the data for the first time")
    saved_file.parent.mkdir(parents=True, exist_ok=True)
    prepared_data = build_prepared_data()
    joblib.dump(prepared_data, saved_file)
    return prepared_data
