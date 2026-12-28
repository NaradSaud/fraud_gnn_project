import numpy
import pytest
from sklearn.metrics import average_precision_score

from fraud_detection.evaluation.statistical_tests import (WeightedPrecisionRecallAuc,
                                                          compare_two_models)


@pytest.fixture
def example():
    """3,000 transactions, one useful model and one that only guesses."""
    random_generator = numpy.random.default_rng(0)
    labels = (random_generator.random(3000) < 0.1).astype(int)
    good_scores = labels + random_generator.normal(size=3000)
    random_scores = random_generator.random(3000)
    return labels, good_scores, random_scores


def test_fast_measure_equals_scikit_learn(example):
    labels, good_scores, _ = example
    row_weights = numpy.random.default_rng(1).integers(0, 4, size=len(labels))
    fast_result = WeightedPrecisionRecallAuc(labels, good_scores).calculate(row_weights)
    expected = average_precision_score(labels, good_scores, sample_weight=row_weights)
    assert fast_result == pytest.approx(expected)


def test_same_model_has_no_difference(example):
    labels, good_scores, _ = example
    result = compare_two_models(
        labels, [good_scores], [good_scores], numpy.arange(len(labels)), 50)
    assert result["difference"] == 0 and result["zero_is_inside"]


def test_clearly_better_model_is_found(example):
    labels, good_scores, random_scores = example
    result = compare_two_models(
        labels, [good_scores], [random_scores], numpy.arange(len(labels)), 200)
    assert result["lower_95"] > 0
