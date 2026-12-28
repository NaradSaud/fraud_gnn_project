"""Experiment E4: what does GraphSAGE look at?"""
import logging

import numpy
import torch
from sklearn.metrics import average_precision_score
from xgboost import DMatrix

from fraud_detection.common import settings
from fraud_detection.common.errors import ProjectError
from fraud_detection.common.files import write_json
from fraud_detection.experiments.run_storage import load_model, load_result
from fraud_detection.graph.graph_construction import (NO_NEIGHBOUR,
                                                      TransactionGraph, build_graph)
from fraud_detection.models.neural_models import ModelTensors
from fraud_detection.models.neural_training import calculate_scores, create_tensors
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
CASES_PER_GROUP = {"correct_detection": 20, "false_alarm": 15, "missed_fraud": 15}
ROWS_FOR_XGBOOST_EXPLANATION = 20_000


def compare_with_and_without_links(model, tensors, prepared_data, graph,
                                   threshold: float) -> dict:
    """Take all links away from the trained model and score the test period again."""
    test_rows = prepared_data.periods.test_rows
    test_labels = prepared_data.labels[test_rows]
    # a graph of the same shape, but every place is empty
    empty_graph = TransactionGraph(numpy.full_like(graph.neighbour_table, NO_NEIGHBOUR))
    tensors_without_links = create_tensors(prepared_data.scaled_features, empty_graph)

    scores_with_links = calculate_scores(model, tensors, test_rows)
    scores_without_links = calculate_scores(model, tensors_without_links, test_rows)
    # != is True where one version says fraud and the other says genuine
    decision_changed = (
        (scores_with_links >= threshold) != (scores_without_links >= threshold))
    return {
        "precision_recall_auc_with_links":
            float(average_precision_score(test_labels, scores_with_links)),
        "precision_recall_auc_without_links":
            float(average_precision_score(test_labels, scores_without_links)),
        "average_score_change":
            float(numpy.abs(scores_with_links - scores_without_links).mean()),
        "share_of_changed_decisions": float(decision_changed.mean()),
    }


def choose_cases(scores, labels, threshold: float) -> dict:
    """Pick random examples of each kind. The numbers are positions in the test set."""
    # flatnonzero gives the positions where the condition is True
    is_flagged, is_fraud = scores >= threshold, labels == 1
    positions_per_group = {
        "correct_detection": numpy.flatnonzero(is_flagged & is_fraud),
        "false_alarm": numpy.flatnonzero(is_flagged & ~is_fraud),
        "missed_fraud": numpy.flatnonzero(~is_flagged & is_fraud),
    }
    random_generator = numpy.random.default_rng(RANDOM_SEED)
    return {
        group_name: random_generator.choice(
            positions, min(CASES_PER_GROUP[group_name], len(positions)), replace=False)
        for group_name, positions in positions_per_group.items()
    }


def score_without_one_neighbour(model, tensors: ModelTensors, row: int,
                                place: int) -> float:
    """Remove one neighbour for a moment, score the transaction, put it back."""
    # clone() makes a real copy, so we can restore the values afterwards
    original_neighbours = tensors.neighbour_table[row].clone()
    original_average = tensors.neighbour_averages[row].clone()

    tensors.neighbour_table[row, place] = NO_NEIGHBOUR
    # the average has to be calculated again without the removed neighbour
    remaining_rows = tensors.neighbour_table[row]
    remaining_rows = remaining_rows[remaining_rows != NO_NEIGHBOUR]
    if len(remaining_rows) > 0:
        tensors.neighbour_averages[row] = tensors.features[remaining_rows].mean(dim=0)
    else:
        tensors.neighbour_averages[row] = 0.0
    score = calculate_scores(model, tensors, numpy.array([row]))[0]

    tensors.neighbour_table[row] = original_neighbours
    tensors.neighbour_averages[row] = original_average
    return float(score)


def measure_each_neighbour(model, tensors, row: int) -> dict[int, float]:
    """Neighbour row -> how much the score moves when this neighbour is removed."""
    original_score = float(calculate_scores(model, tensors, numpy.array([row]))[0])
    effects = {}
    for place, neighbour_row in enumerate(tensors.neighbour_table[row].tolist()):
        if neighbour_row != NO_NEIGHBOUR:
            new_score = score_without_one_neighbour(model, tensors, row, place)
            effects[neighbour_row] = abs(original_score - new_score)
    return effects


def calculate_gradient_times_input(model, tensors, row: int) -> torch.Tensor:
    """Row 0 of the answer is the transaction itself, the others are its neighbours."""
    neighbour_rows = tensors.neighbour_table[row]
    neighbour_rows = neighbour_rows[neighbour_rows != NO_NEIGHBOUR]
    number_of_neighbours = len(neighbour_rows)

    # a tiny graph with this transaction at place 0 and its neighbours after it
    # requires_grad_() tells PyTorch: "I want to know the gradient of these numbers"
    small_features = torch.cat(
        [tensors.features[[row]], tensors.features[neighbour_rows]]).requires_grad_()
    small_averages = torch.cat(
        [small_features[1:].mean(dim=0, keepdim=True),
         tensors.neighbour_averages[neighbour_rows]])
    small_table = torch.arange(1, number_of_neighbours + 1).unsqueeze(0)

    model.eval()
    raw_score = model(torch.tensor([0]),
                      ModelTensors(small_features, small_averages, small_table))
    # backward() calculates how much each input number moves the score
    raw_score.sum().backward()
    return (small_features.grad * small_features).detach()


def find_top_xgboost_features(prepared_data, number_of_features: int = 10) -> list[str]:
    """Average size of the SHAP values, which XGBoost can calculate itself."""
    model = load_model("xgboost", RANDOM_SEED)
    test_rows = prepared_data.periods.test_rows
    chosen_rows = numpy.random.default_rng(RANDOM_SEED).choice(
        test_rows, min(ROWS_FOR_XGBOOST_EXPLANATION, len(test_rows)), replace=False)
    contributions = model.get_booster().predict(
        DMatrix(prepared_data.features.iloc[chosen_rows]),
        pred_contribs=True, iteration_range=(0, model.best_iteration + 1))
    # the last column is the base value, not a feature
    importance = numpy.abs(contributions[:, :-1]).mean(axis=0)
    top_positions = importance.argsort()[::-1][:number_of_features]
    return prepared_data.features.columns[top_positions].tolist()


def run_explainability(prepared_data: PreparedData) -> None:
    """The stage "explain". It uses saved models and trains nothing."""
    model = load_model("graph_sage_real_links", RANDOM_SEED)
    threshold = load_result("graph_sage_real_links", RANDOM_SEED)["threshold"]
    graph = build_graph(prepared_data.link_columns)
    tensors = create_tensors(prepared_data.scaled_features, graph)
    test_rows = prepared_data.periods.test_rows
    labels = prepared_data.labels

    # part 1: all links at once
    report = compare_with_and_without_links(
        model, tensors, prepared_data, graph, threshold)

    # part 2 and 3: a few cases in detail
    test_scores = calculate_scores(model, tensors, test_rows)
    cases = choose_cases(test_scores, labels[test_rows], threshold)
    own_shares, own_importance, strongest_neighbour_is_fraud = [], [], []
    for group_name, positions in cases.items():
        total_effects = []
        for row in test_rows[positions]:
            effects = measure_each_neighbour(model, tensors, int(row))
            if not effects:
                continue                                 # no neighbours to explain
            total_effects.append(sum(effects.values()))
            # max(..., key=effects.get) finds the neighbour with the largest effect
            strongest_neighbour_is_fraud.append(labels[max(effects, key=effects.get)])

            attribution = calculate_gradient_times_input(model, tensors, int(row)).abs()
            # row 0 is the transaction itself, the other rows are its neighbours
            own_shares.append(float(attribution[0].sum() / attribution.sum()))
            own_importance.append(attribution[0].numpy())
        if total_effects:
            report[f"neighbour_effect_{group_name}"] = float(numpy.mean(total_effects))

    if not own_shares:
        raise ProjectError("None of the chosen cases has a neighbour to explain")

    # part 4: compare the important features of both models
    top_positions = numpy.mean(own_importance, axis=0).argsort()[::-1][:10]
    top_graph_sage_features = prepared_data.features.columns[top_positions].tolist()
    top_xgboost_features = find_top_xgboost_features(prepared_data)
    report |= {
        "cases_explained": len(own_shares),
        "share_of_own_features": float(numpy.mean(own_shares)),
        "strongest_neighbour_is_fraud": float(numpy.mean(strongest_neighbour_is_fraud)),
        "top_graph_sage_features": top_graph_sage_features,
        "top_xgboost_features": top_xgboost_features,
        "shared_top_features": sorted(
            set(top_graph_sage_features) & set(top_xgboost_features)),
    }
    write_json(settings.OUTPUT_FOLDER / "explainability.json", report)
    for name, value in report.items():
        logger.info("%s: %s", name, value)
