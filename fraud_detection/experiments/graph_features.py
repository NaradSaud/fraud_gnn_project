"""Experiment E5: give facts from the graph to XGBoost as extra columns."""
import logging

import numpy
import pandas

from fraud_detection.common import settings
from fraud_detection.experiments.hyperparameter_tuning import load_best_settings
from fraud_detection.experiments.run_storage import (FailedRuns, find_missing_seeds,
                                                     save_run)
from fraud_detection.graph.graph_construction import (TransactionGraph,
                                                      average_over_neighbours,
                                                      build_graph, create_link_values)
from fraud_detection.models.table_models import train_xgboost
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 24 * 60 * 60
DAYS_UNTIL_LABEL_IS_KNOWN = 30      # an assumption: the data has no report dates


def create_structural_features(prepared_data: PreparedData,
                               graph: TransactionGraph) -> pandas.DataFrame:
    """Seven columns that use links, times and amounts, but no fraud labels."""
    times = pandas.Series(prepared_data.transaction_times)
    amounts = prepared_data.transaction_amounts.astype("float32")
    new_columns = {}

    for key_name in settings.LINK_KEYS:
        link_values = create_link_values(prepared_data.link_columns, key_name)
        times_grouped_by_link = times.groupby(link_values)
        # cumcount counts the earlier rows of the group: 0, 1, 2, ...
        # So a transaction never counts itself.
        new_columns[f"{key_name}_earlier_transactions"] = times_grouped_by_link.cumcount()
        # shift(1) is the time of the previous transaction with the same link value
        new_columns[f"{key_name}_seconds_since_last"] = (
            times - times_grouped_by_link.shift(1))

    # [:, None] makes a table with one column, [:, 0] takes the column out again
    average_amounts = average_over_neighbours(graph, amounts[:, None])[:, 0]
    has_neighbour = graph.neighbour_counts > 0
    # "no neighbours" must be an empty cell, not the amount 0
    average_amounts = numpy.where(has_neighbour, average_amounts, numpy.nan)
    new_columns["number_of_neighbours"] = graph.neighbour_counts
    new_columns["average_neighbour_amount"] = average_amounts
    new_columns["amount_compared_with_neighbours"] = amounts / average_amounts
    return pandas.DataFrame(new_columns).astype("float32")


def create_known_label_features(prepared_data: PreparedData) -> pandas.DataFrame:
    """Four columns about earlier linked transactions whose label is already known.

    A label counts as known only if the earlier transaction is in the training
    period and at least 30 days older than the current transaction.
    """
    new_columns = {}
    for key_name in settings.LINK_KEYS:
        history = pandas.DataFrame({
            "link_value": create_link_values(prepared_data.link_columns, key_name),
            "time": prepared_data.transaction_times,
            "label": prepared_data.labels,
        }).iloc[prepared_data.periods.training_rows]

        # Running totals for each link value, in time order. Example for one card:
        #   label         0  1  0  1
        #   transactions  1  2  3  4
        #   frauds        0  1  1  2
        history_grouped_by_link = history.groupby("link_value")
        known_history = history[["link_value", "time"]].assign(
            known_transactions=history_grouped_by_link.cumcount() + 1,
            known_frauds=history_grouped_by_link["label"].cumsum())

        # Every transaction asks: "what was known about my card 30 days ago?"
        questions = pandas.DataFrame({
            "link_value": create_link_values(prepared_data.link_columns, key_name),
            "newest_known_time": prepared_data.transaction_times
            - DAYS_UNTIL_LABEL_IS_KNOWN * SECONDS_PER_DAY,
        })
        # merge_asof finds the last running total before that moment
        answers = pandas.merge_asof(
            questions, known_history, left_on="newest_known_time", right_on="time",
            by="link_value", direction="backward")

        new_columns[f"{key_name}_known_transactions"] = (
            answers["known_transactions"].fillna(0))
        # stays empty when nothing was known yet, XGBoost can handle that
        new_columns[f"{key_name}_known_fraud_share"] = (
            answers["known_frauds"] / answers["known_transactions"])
    return pandas.DataFrame(new_columns).astype("float32")


def run_graph_feature_experiment(prepared_data: PreparedData) -> None:
    """The stage "graph-features"."""
    xgboost_settings = load_best_settings()["xgboost"]
    graph = build_graph(prepared_data.link_columns)
    structural_features = create_structural_features(prepared_data, graph)
    known_label_features = create_known_label_features(prepared_data)

    # The columns with labels are tested separately, because labels can leak
    feature_tables = {
        "xgboost_with_structure": [prepared_data.features, structural_features],
        "xgboost_with_structure_and_labels": [
            prepared_data.features, structural_features, known_label_features],
    }
    failed_runs = FailedRuns()
    for model_name, parts in feature_tables.items():
        all_features = pandas.concat(parts, axis=1)       # columns side by side
        logger.info("%s has %d columns", model_name, all_features.shape[1])
        for random_seed in find_missing_seeds(model_name, settings.RANDOM_SEEDS):
            with failed_runs.continue_after_error(f"{model_name}, seed {random_seed}"):
                trained_model = train_xgboost(
                    prepared_data, random_seed, features=all_features, **xgboost_settings)
                save_run(model_name, random_seed, trained_model, prepared_data)
    failed_runs.raise_if_any()
