"""Choose the settings of each model with validation data only."""
import itertools
import logging

import pandas
from sklearn.metrics import average_precision_score

from fraud_detection.common import settings
from fraud_detection.common.errors import StageOrderError
from fraud_detection.common.files import read_json, write_json
from fraud_detection.graph.graph_construction import build_graph
from fraud_detection.models.neural_models import GraphSAGE, MultilayerPerceptron
from fraud_detection.models.neural_training import create_tensors, train_neural_model
from fraud_detection.models.table_models import train_xgboost
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

TUNING_SEED = 42
BEST_SETTINGS_FILE = settings.OUTPUT_FOLDER / "best_settings.json"
TRIALS_FILE = settings.OUTPUT_FOLDER / "tuning_trials.csv"

# Every combination is tried: 3 x 2 = 6 for XGBoost, 2 x 2 = 4 for each network
XGBOOST_CHOICES = {"maximum_depth": [6, 8, 10], "learning_rate": [0.05, 0.1]}
NEURAL_CHOICES = {"hidden_units": [64, 128], "learning_rate": [0.001, 0.003]}


def list_combinations(choices: dict) -> list[dict]:
    """{'a': [1, 2], 'b': [3]} becomes [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]."""
    return [dict(zip(choices, values, strict=True))
            for values in itertools.product(*choices.values())]


def try_all_combinations(model_name: str, choices: dict, train_function,
                         prepared_data: PreparedData) -> list[dict]:
    """Train once per combination and record the validation PR-AUC."""
    validation_rows = prepared_data.periods.validation_rows
    trials = []
    for combination in list_combinations(choices):
        # **combination: {"learning_rate": 0.1} becomes learning_rate=0.1
        trained_model = train_function(**combination)
        validation_result = average_precision_score(
            prepared_data.labels[validation_rows],
            trained_model.score_rows(validation_rows))
        logger.info("%s %s: validation PR-AUC %.3f",
                    model_name, combination, validation_result)
        trials.append({"model_name": model_name, "settings": combination,
                       "validation_precision_recall_auc": validation_result,
                       **trained_model.details})
    return trials


def tune_all_models(prepared_data: PreparedData) -> None:
    """The stage "tune"."""
    if BEST_SETTINGS_FILE.exists():
        logger.info("Tuning is already done, see %s", BEST_SETTINGS_FILE)
        return

    def train_xgboost_with(**combination):
        return train_xgboost(prepared_data, TUNING_SEED, **combination)

    trials = try_all_combinations(
        "xgboost", XGBOOST_CHOICES, train_xgboost_with, prepared_data)

    # both networks get the same four trials, so the comparison is fair
    real_graph = build_graph(prepared_data.link_columns)
    for model_name, model_class, graph in [
            ("multilayer_perceptron", MultilayerPerceptron, None),
            ("graph_sage", GraphSAGE, real_graph)]:
        tensors = create_tensors(prepared_data.scaled_features, graph)

        # model_class=model_class keeps the value of this round of the loop
        def train_network_with(model_class=model_class, tensors=tensors, **combination):
            return train_neural_model(
                model_class, prepared_data, tensors, TUNING_SEED, **combination)

        trials += try_all_combinations(
            model_name, NEURAL_CHOICES, train_network_with, prepared_data)

    save_best_settings(trials)


def save_best_settings(trials: list[dict]) -> None:
    trials_table = pandas.DataFrame(trials)
    trials_table.to_csv(TRIALS_FILE, index=False)     # all trials, for the report

    # idxmax gives the row number of the highest value in each group
    row_of_best_trial = trials_table.groupby("model_name")[
        "validation_precision_recall_auc"].idxmax()
    best_trials = trials_table.loc[row_of_best_trial]
    best_settings = dict(
        zip(best_trials["model_name"], best_trials["settings"], strict=True))
    write_json(BEST_SETTINGS_FILE, best_settings)
    logger.info("Best settings: %s", best_settings)


def load_best_settings() -> dict:
    if not BEST_SETTINGS_FILE.exists():
        raise StageOrderError("Run the tuning first: python main.py tune")
    return read_json(BEST_SETTINGS_FILE)
