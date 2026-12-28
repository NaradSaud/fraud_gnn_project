import numpy
import pytest

from fraud_detection.evaluation.measures import calculate_measures, find_best_threshold

LABELS = numpy.array([0, 0, 1, 1])


def test_perfect_scores_give_perfect_measures():
    scores = numpy.array([0.1, 0.2, 0.8, 0.9])
    threshold = find_best_threshold(LABELS, scores)
    measures = calculate_measures(LABELS, scores, threshold)
    assert threshold == pytest.approx(0.8)
    assert measures["precision_recall_auc"] == 1.0
    assert measures["f1"] == 1.0


def test_measures_worked_out_by_hand():
    # flagged: the 2nd, 3rd and 4th row. Two of these three are fraud.
    measures = calculate_measures(
        LABELS, numpy.array([0.1, 0.7, 0.8, 0.9]), threshold=0.5)
    assert measures["precision"] == pytest.approx(2 / 3)
    assert measures["recall"] == 1.0
