import joblib
import numpy
import pandas
import pytest

from fraud_detection.common.errors import StageOrderError
from fraud_detection.prediction import predict_new_transactions as prediction
from fraud_detection.preparation.feature_preparation import FeaturePreparation


class FakeModel:
    """Stands in for XGBoost, so the test needs no training."""

    def predict_proba(self, features):
        scores = (features["amount"] > 100).to_numpy(dtype=float)
        return numpy.column_stack([1 - scores, scores])


@pytest.fixture
def new_transactions():
    return pandas.DataFrame({"TransactionID": [1, 2], "amount": [10.0, 500.0]})


def test_new_transactions_are_scored(new_transactions, tmp_path, monkeypatch):
    # monkeypatch replaces functions for this one test only
    feature_preparation = FeaturePreparation()
    feature_preparation.learn_from_training(new_transactions)
    saved_file = tmp_path / "feature_preparation.joblib"
    joblib.dump(feature_preparation, saved_file)
    monkeypatch.setattr(prediction, "get_feature_preparation_file", lambda: saved_file)
    monkeypatch.setattr(prediction, "load_model", lambda *_: FakeModel())
    monkeypatch.setattr(prediction, "load_result", lambda *_: {"threshold": 0.5})

    predictions = prediction.create_predictions(new_transactions)
    assert predictions["is_flagged"].tolist() == [False, True]


def test_missing_preparation_gives_a_clear_error(new_transactions, tmp_path, monkeypatch):
    monkeypatch.setattr(
        prediction, "get_feature_preparation_file", lambda: tmp_path / "missing")
    with pytest.raises(StageOrderError, match="prepare"):
        prediction.create_predictions(new_transactions)
