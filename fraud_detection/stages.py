"""The list of stages. main.py runs them by name."""
from collections.abc import Callable
from dataclasses import dataclass

from fraud_detection.evaluation.explainability import run_explainability
from fraud_detection.evaluation.statistical_tests import run_statistical_tests
from fraud_detection.experiments.first_checks import (check_neural_models,
                                                      check_table_models)
from fraud_detection.experiments.graph_features import run_graph_feature_experiment
from fraud_detection.experiments.hyperparameter_tuning import tune_all_models
from fraud_detection.experiments.main_comparison import (run_graph_designs,
                                                         run_main_comparison)
from fraud_detection.experiments.results_report import create_report
from fraud_detection.ingestion.load_csv_to_mongodb import ingest_training_data
from fraud_detection.prediction.predict_new_transactions import (
    ingest_new_transactions, predict_new_transactions)
from fraud_detection.preparation.data_exploration import explore


@dataclass
class Stage:
    run: Callable                      # the function that does the work
    needs_prepared_data: bool = True   # does the function want the prepared data?
    is_part_of_all: bool = True        # does "python main.py all" include it?


def do_nothing(prepared_data) -> None:
    """The stage "prepare" only needs the prepared data to be built and saved."""


STAGES = {
    "ingest": Stage(ingest_training_data, needs_prepared_data=False),
    "explore": Stage(explore, needs_prepared_data=False),
    "prepare": Stage(do_nothing),
    "check-tables": Stage(check_table_models, is_part_of_all=False),
    "check-networks": Stage(check_neural_models, is_part_of_all=False),
    "tune": Stage(tune_all_models),
    "compare": Stage(run_main_comparison),
    "graph-designs": Stage(run_graph_designs),
    "graph-features": Stage(run_graph_feature_experiment),
    "statistics": Stage(run_statistical_tests),
    "explain": Stage(run_explainability),
    "report": Stage(create_report),
    "ingest-new": Stage(ingest_new_transactions, needs_prepared_data=False,
                        is_part_of_all=False),
    "predict": Stage(predict_new_transactions, needs_prepared_data=False,
                     is_part_of_all=False),
}
