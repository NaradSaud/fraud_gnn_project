import pytest

from fraud_detection.common.errors import ModelTrainingError
from fraud_detection.common.run_manifest import list_settings
from fraud_detection.experiments.hyperparameter_tuning import list_combinations
from fraud_detection.experiments.run_storage import FailedRuns


def test_all_combinations_are_listed():
    combinations = list_combinations({"depth": [6, 8], "rate": [0.1]})
    assert combinations == [{"depth": 6, "rate": 0.1}, {"depth": 8, "rate": 0.1}]


def test_one_failure_does_not_stop_the_others_but_is_reported():
    failed_runs = FailedRuns()
    finished_runs = []
    for run_name in ["first", "second", "third"]:
        with failed_runs.continue_after_error(run_name):
            if run_name == "second":
                raise ValueError("this run is broken")
            finished_runs.append(run_name)

    assert finished_runs == ["first", "third"]
    with pytest.raises(ModelTrainingError, match="second"):
        failed_runs.raise_if_any()


def test_manifest_never_contains_the_database_address():
    assert "MONGODB_URL" not in list_settings()
