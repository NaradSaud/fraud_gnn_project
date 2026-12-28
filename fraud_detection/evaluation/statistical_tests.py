"""Is the difference between two models real, or could it be luck?"""
import logging

import numpy
import pandas

from fraud_detection.common import settings
from fraud_detection.experiments.run_storage import load_test_scores
from fraud_detection.graph.graph_construction import create_link_values
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
REPEATS = {"transaction": 1000, "card": 2000}      # what is resampled -> how often

COMPARISONS = [
    # (first model, second model): the result is first minus second
    ("xgboost", "graph_sage_real_links"),
    ("xgboost", "random_forest"),
    ("graph_sage_real_links", "multilayer_perceptron"),
    ("graph_sage_real_links", "graph_sage_random_links"),
    ("graph_convolutional_network", "multilayer_perceptron"),
    ("xgboost_with_structure", "xgboost"),
    ("xgboost_with_structure_and_labels", "xgboost"),
    ("xgboost_with_structure_and_labels", "xgboost_with_structure"),
]


class WeightedPrecisionRecallAuc:
    """PR-AUC when each row counts a different number of times.

    scikit-learn sorts the scores in every call. Here they are sorted once, because
    the bootstrap calls this thousands of times with the same scores.
    """

    def __init__(self, labels: numpy.ndarray, scores: numpy.ndarray):
        # -scores sorts from the highest to the lowest score
        self.rows_by_score = numpy.argsort(-scores, kind="stable")
        self.sorted_labels = labels[self.rows_by_score]

    def calculate(self, row_weights: numpy.ndarray) -> float:
        """row_weights: how often each row was drawn, for example 0, 1 or 2 times."""
        sorted_weights = row_weights[self.rows_by_score]
        fraud_weights = sorted_weights * self.sorted_labels
        # cumsum is a running total: walk down the list and count
        flagged_so_far = numpy.cumsum(sorted_weights)
        frauds_so_far = numpy.cumsum(fraud_weights)
        precision = frauds_so_far / numpy.maximum(flagged_so_far, 1)
        return float((precision * fraud_weights).sum() / fraud_weights.sum())


def average_measure(measures: list, row_weights: numpy.ndarray) -> float:
    """The mean PR-AUC over the seeds of one model."""
    return float(numpy.mean([measure.calculate(row_weights) for measure in measures]))


def compare_two_models(labels: numpy.ndarray, first_scores: list, second_scores: list,
                       group_numbers: numpy.ndarray, number_of_repeats: int) -> dict:
    """Paired bootstrap: both models are measured on the same resampled groups."""
    first_measures = [
        WeightedPrecisionRecallAuc(labels, scores) for scores in first_scores]
    second_measures = [
        WeightedPrecisionRecallAuc(labels, scores) for scores in second_scores]

    def calculate_difference(row_weights):
        return (average_measure(first_measures, row_weights)
                - average_measure(second_measures, row_weights))

    random_generator = numpy.random.default_rng(RANDOM_SEED)
    number_of_groups = group_numbers.max() + 1
    differences = numpy.empty(number_of_repeats)
    for repeat in range(number_of_repeats):
        # draw groups with replacement: a group can appear 0, 1, 2 or more times
        drawn_groups = random_generator.integers(0, number_of_groups, number_of_groups)
        times_drawn = numpy.bincount(drawn_groups, minlength=number_of_groups)
        # times_drawn[group_numbers] gives every row the count of its group
        differences[repeat] = calculate_difference(times_drawn[group_numbers])

    # 95% of all differences lie between these two limits
    lower_limit, upper_limit = numpy.percentile(differences, [2.5, 97.5])
    smaller_side = min((differences <= 0).mean(), (differences >= 0).mean())
    return {
        "difference": calculate_difference(numpy.ones(len(labels))),
        "lower_95": lower_limit,
        "upper_95": upper_limit,
        # with 1000 repeats we can't know a value below 1/1000
        "p_value": max(min(2 * smaller_side, 1.0), 1 / number_of_repeats),
        "zero_is_inside": bool(lower_limit <= 0 <= upper_limit),
    }


def run_statistical_tests(prepared_data: PreparedData) -> None:
    """The stage "statistics"."""
    test_rows = prepared_data.periods.test_rows
    test_labels = prepared_data.labels[test_rows]
    card_values = create_link_values(prepared_data.link_columns, "card_identity")
    group_numbers = {
        "transaction": numpy.arange(len(test_rows)),            # each row is a group
        "card": pandas.factorize(card_values[test_rows])[0],    # each card is a group
    }

    results = []
    for first_model, second_model in COMPARISONS:
        first_scores = load_test_scores(first_model)
        second_scores = load_test_scores(second_model)
        if not first_scores or not second_scores:
            logger.warning("Skipped %s and %s: no saved scores",
                           first_model, second_model)
            continue
        for resampled_unit, number_of_repeats in REPEATS.items():
            comparison = compare_two_models(
                test_labels, first_scores, second_scores,
                group_numbers[resampled_unit], number_of_repeats)
            results.append({"first_model": first_model, "second_model": second_model,
                            "resampled": resampled_unit, **comparison})
            # %+.3f writes the number with its sign, for example +0.124
            logger.info("%s minus %s, by %s: %+.3f [%+.3f, %+.3f]",
                        first_model, second_model, resampled_unit,
                        comparison["difference"], comparison["lower_95"],
                        comparison["upper_95"])

    pandas.DataFrame(results).to_csv(
        settings.OUTPUT_FOLDER / "statistical_tests.csv", index=False)
