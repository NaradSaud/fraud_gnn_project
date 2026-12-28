"""Measure how good the fraud scores are."""
import numpy
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def find_best_threshold(labels: numpy.ndarray, scores: numpy.ndarray) -> float:
    """The cut-off with the highest F1. Use validation data here, never test data."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # F1 combines both. maximum(...) avoids a division by zero.
    f1_values = 2 * precision * recall / numpy.maximum(precision + recall, 1e-12)
    # the last pair of precision and recall has no threshold, so leave it out
    return float(thresholds[f1_values[:-1].argmax()])


def calculate_measures(labels: numpy.ndarray, scores: numpy.ndarray,
                       threshold: float) -> dict:
    is_flagged = scores >= threshold
    return {
        # these two use the scores directly and need no threshold
        "precision_recall_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        # how many flagged transactions are really fraud?
        "precision": float(precision_score(labels, is_flagged, zero_division=0)),
        # how many frauds did we find?
        "recall": float(recall_score(labels, is_flagged)),
        "f1": float(f1_score(labels, is_flagged)),
    }


def evaluate_model(trained_model, prepared_data) -> dict:
    """Choose the threshold on validation, then measure once on test."""
    labels, periods = prepared_data.labels, prepared_data.periods
    validation_scores = trained_model.score_rows(periods.validation_rows)
    threshold = find_best_threshold(labels[periods.validation_rows], validation_scores)

    test_scores = trained_model.score_rows(periods.test_rows)
    return calculate_measures(labels[periods.test_rows], test_scores, threshold)
