import numpy
import pandas
import pytest

from fraud_detection.common.errors import DataLeakageError, DataValidationError
from fraud_detection.preparation.feature_preparation import FeaturePreparation
from fraud_detection.preparation.time_split import split_by_time
from fraud_detection.preparation.transaction_table import join_and_sort


@pytest.fixture
def small_table() -> pandas.DataFrame:
    """Ten transactions. The first seven are the training period."""
    return pandas.DataFrame({
        "TransactionID": range(10),
        "TransactionDT": range(100, 110),
        "isFraud": [0, 0, 1, 0, 0, 0, 0, 1, 0, 1],
        "amount": [1.0, 2.0, numpy.nan, 4.0, 5.0, 6.0, 7.0, 800.0, 900.0, 1000.0],
        "product": ["A", "A", "B", "A", "B", "A", "A", "C", "A", "A"],
    })


@pytest.fixture
def preparation(small_table) -> FeaturePreparation:
    feature_preparation = FeaturePreparation()
    feature_preparation.learn_from_training(small_table.iloc[:7])
    return feature_preparation


def test_join_keeps_transactions_without_identity(small_table):
    identities = pandas.DataFrame({"TransactionID": [3], "device": ["phone"]})
    joined_table = join_and_sort(small_table.iloc[::-1], identities)
    assert len(joined_table) == 10
    assert joined_table["TransactionDT"].is_monotonic_increasing


def test_periods_are_in_time_order_and_do_not_overlap(small_table):
    periods = split_by_time(small_table)
    assert periods.training_rows.max() < periods.validation_rows.min()
    assert periods.validation_rows.max() < periods.test_rows.min()


def test_unsorted_data_is_refused(small_table):
    with pytest.raises(DataLeakageError):
        split_by_time(small_table.iloc[::-1])


def test_text_unseen_in_training_becomes_zero(preparation, small_table):
    features = preparation.create_features(small_table)
    assert features["product"].iloc[7] == 0          # "C" is not in the first 7 rows
    assert features["product"].iloc[0] == pytest.approx(5 / 7)


def test_future_rows_do_not_change_past_features(preparation, small_table):
    """The leakage test: change the future, and the past must stay the same."""
    changed_table = small_table.copy()
    changed_table.loc[7:, "amount"] = -5000.0

    original = preparation.scale(preparation.create_features(small_table))
    changed = preparation.scale(preparation.create_features(changed_table))
    numpy.testing.assert_array_equal(original[:7], changed[:7])


def test_missing_feature_column_gives_a_clear_error(preparation, small_table):
    with pytest.raises(DataValidationError, match="amount"):
        preparation.create_features(small_table.drop(columns="amount"))
