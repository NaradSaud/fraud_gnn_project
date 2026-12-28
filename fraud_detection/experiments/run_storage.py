"""Save every finished run, so a stopped program can continue where it was."""
import contextlib
import logging
import time

import joblib
import numpy
import pandas

from fraud_detection.common import settings
from fraud_detection.common.errors import ModelTrainingError, StageOrderError
from fraud_detection.common.files import read_json, write_json
from fraud_detection.evaluation.measures import calculate_measures, find_best_threshold
from fraud_detection.graph.graph_construction import create_link_values
from fraud_detection.models.trained_model import TrainedModel
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

RUN_FOLDER = settings.OUTPUT_FOLDER / "runs"


def get_run_file(model_name: str, random_seed: int, ending: str):
    """For example outputs/runs/xgboost__seed_42.json"""
    return RUN_FOLDER / f"{model_name}__seed_{random_seed}{ending}"


def find_missing_seeds(model_name: str, random_seeds: list[int]) -> list[int]:
    """Seeds that still have to run for this model."""
    return [random_seed for random_seed in random_seeds
            if not get_run_file(model_name, random_seed, ".json").exists()]


class FailedRuns:
    """Lets the other models continue when one model fails.

    Without this, an error at 2 a.m. in run 5 would cost you the runs 6 to 20.
    """

    def __init__(self):
        self.names = []

    @contextlib.contextmanager
    def continue_after_error(self, run_name: str):
        """Use it like this: `with failed_runs.continue_after_error("xgboost"):`"""
        try:
            yield                                     # the code inside "with" runs here
        except Exception:
            logger.exception("%s failed, continuing with the next run", run_name)
            self.names.append(run_name)

    def raise_if_any(self) -> None:
        """Call this at the end. A failed run must never stay unnoticed."""
        if self.names:
            raise ModelTrainingError(
                f"These runs failed: {self.names}. Start the same command again "
                "after fixing the problem. Finished runs are skipped.")


def measure_seen_and_new_cards(prepared_data: PreparedData,
                               test_scores: numpy.ndarray) -> dict:
    """PR-AUC for cards that appeared in training and for cards that did not."""
    periods = prepared_data.periods
    card_numbers = create_link_values(prepared_data.link_columns, "card_identity")
    is_seen = numpy.isin(
        card_numbers[periods.test_rows], card_numbers[periods.training_rows])
    test_labels = prepared_data.labels[periods.test_rows]

    results = {}
    # ~is_seen means "not seen"
    for group_name, is_in_group in [("seen_cards", is_seen), ("new_cards", ~is_seen)]:
        if test_labels[is_in_group].sum() == 0:
            continue                       # possible in quick trials with few rows
        measures = calculate_measures(
            test_labels[is_in_group], test_scores[is_in_group], threshold=0.5)
        results[f"precision_recall_auc_{group_name}"] = measures["precision_recall_auc"]
    return results


def save_run(model_name: str, random_seed: int, trained_model: TrainedModel,
             prepared_data: PreparedData, preparation_seconds: float = 0.0) -> None:
    """Score validation and test, measure everything and write it to disk."""
    labels, periods = prepared_data.labels, prepared_data.periods

    # the threshold comes from validation, never from test
    validation_scores = trained_model.score_rows(periods.validation_rows)
    threshold = find_best_threshold(labels[periods.validation_rows], validation_scores)
    validation_measures = calculate_measures(
        labels[periods.validation_rows], validation_scores, threshold)

    # score the test period and measure the time for research question 3
    start_time = time.perf_counter()
    test_scores = trained_model.score_rows(periods.test_rows)
    scoring_seconds = time.perf_counter() - start_time

    result = {
        "model_name": model_name,
        "random_seed": random_seed,
        "threshold": threshold,
        "validation_precision_recall_auc": validation_measures["precision_recall_auc"],
        # ** unpacks a dictionary: all its entries are added here
        **calculate_measures(labels[periods.test_rows], test_scores, threshold),
        **measure_seen_and_new_cards(prepared_data, test_scores),
        "preparation_seconds": preparation_seconds,
        "training_seconds": trained_model.training_seconds,
        "scoring_milliseconds_per_1000":
            scoring_seconds * 1000 / (len(periods.test_rows) / 1000),
        **trained_model.details,
    }

    RUN_FOLDER.mkdir(parents=True, exist_ok=True)
    numpy.save(get_run_file(model_name, random_seed, "_test_scores.npy"), test_scores)
    joblib.dump(trained_model.model, get_run_file(model_name, random_seed, ".joblib"))
    # The JSON file is written last. If it exists, the run is complete.
    write_json(get_run_file(model_name, random_seed, ".json"), result)
    logger.info("Saved %s, seed %d: test PR-AUC %.3f",
                model_name, random_seed, result["precision_recall_auc"])


def load_result(model_name: str, random_seed: int) -> dict:
    result_file = get_run_file(model_name, random_seed, ".json")
    if not result_file.exists():
        raise StageOrderError(
            f"There is no saved run of {model_name}. Run: python main.py compare")
    return read_json(result_file)


def load_model(model_name: str, random_seed: int):
    load_result(model_name, random_seed)              # gives a clear error if missing
    return joblib.load(get_run_file(model_name, random_seed, ".joblib"))


def load_test_scores(model_name: str) -> list[numpy.ndarray]:
    """The test scores of all saved seeds of one model."""
    score_files = sorted(RUN_FOLDER.glob(f"{model_name}__seed_*_test_scores.npy"))
    return [numpy.load(score_file) for score_file in score_files]


def load_all_results() -> pandas.DataFrame:
    """One row per run."""
    result_files = sorted(RUN_FOLDER.glob("*.json"))
    if not result_files:
        raise StageOrderError("There are no saved runs. Run: python main.py compare")
    return pandas.DataFrame([read_json(result_file) for result_file in result_files])
