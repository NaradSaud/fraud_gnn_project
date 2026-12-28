"""The three models that read each transaction as one row of a table."""
import time

import pandas
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from fraud_detection.common import settings
from fraud_detection.models.trained_model import TrainedModel
from fraud_detection.preparation.prepared_data import PreparedData


def train_logistic_regression(prepared_data: PreparedData) -> TrainedModel:
    """The simplest model. Every other model has to beat it."""
    training_rows = prepared_data.periods.training_rows
    # class_weight="balanced": errors on the rare frauds count more
    model = LogisticRegression(class_weight="balanced", max_iter=1000)

    # measure only the training, not the loading of the data
    start_time = time.perf_counter()
    model.fit(prepared_data.scaled_features[training_rows],
              prepared_data.labels[training_rows])
    training_seconds = time.perf_counter() - start_time

    # A function inside a function. It remembers `model` and `prepared_data`,
    # so later we only have to pass row numbers.
    def score_rows(rows):
        return model.predict_proba(prepared_data.scaled_features[rows])[:, 1]

    return TrainedModel(model, score_rows, training_seconds)


def train_random_forest(prepared_data: PreparedData, random_seed: int) -> TrainedModel:
    """200 trees that learn independently. Their average is the score."""
    training_rows = prepared_data.periods.training_rows
    # -999 is far away from real values, so a tree can separate "empty" from "filled"
    filled_features = prepared_data.features.fillna(settings.FILL_VALUE_FOR_RANDOM_FOREST)

    model = RandomForestClassifier(
        n_estimators=200,             # number of trees
        min_samples_leaf=5,           # a leaf needs 5 transactions, against memorising
        class_weight="balanced",
        n_jobs=-1,                    # use all processor cores
        random_state=random_seed)

    start_time = time.perf_counter()
    model.fit(filled_features.iloc[training_rows], prepared_data.labels[training_rows])
    training_seconds = time.perf_counter() - start_time

    def score_rows(rows):
        return model.predict_proba(filled_features.iloc[rows])[:, 1]

    return TrainedModel(model, score_rows, training_seconds, {"number_of_trees": 200})


def train_xgboost(prepared_data: PreparedData, random_seed: int, maximum_depth: int,
                  learning_rate: float,
                  features: pandas.DataFrame | None = None) -> TrainedModel:
    """Trees that learn one after the other. Each new tree repairs the last errors.

    Pass `features` to use another feature table, for example with graph columns.
    """
    if features is None:
        features = prepared_data.features
    labels, periods = prepared_data.labels, prepared_data.periods

    model = XGBClassifier(
        n_estimators=1000,                   # at most 1,000 trees
        early_stopping_rounds=50,            # stop after 50 trees without improvement
        max_depth=maximum_depth,             # how many questions one tree may ask
        learning_rate=learning_rate,         # how much one tree may change the score
        subsample=0.8,                       # each tree sees 80% of the rows
        colsample_bytree=0.5,                # and half of the columns
        scale_pos_weight=prepared_data.fraud_weight,   # one fraud counts 27.4 times
        eval_metric="aucpr",                 # the validation measure is PR-AUC
        tree_method="hist",                  # the fast way to build trees on a CPU
        n_jobs=-1,
        random_state=random_seed)

    start_time = time.perf_counter()
    model.fit(
        features.iloc[periods.training_rows], labels[periods.training_rows],
        # XGBoost watches these rows to know when to stop. It doesn't learn from them.
        eval_set=[(features.iloc[periods.validation_rows],
                   labels[periods.validation_rows])],
        verbose=False)
    training_seconds = time.perf_counter() - start_time

    def score_rows(rows):
        # uses the trees up to the best one, not the last 50
        return model.predict_proba(features.iloc[rows])[:, 1]

    details = {"number_of_trees": int(model.best_iteration) + 1,
               "maximum_depth": maximum_depth, "learning_rate": learning_rate}
    return TrainedModel(model, score_rows, training_seconds, details)
