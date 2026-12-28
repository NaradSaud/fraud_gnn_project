import numpy
import pytest
import torch

from fraud_detection.graph.graph_construction import TransactionGraph
from fraud_detection.models.neural_models import (GraphConvolutionalNetwork, GraphSAGE,
                                                  MultilayerPerceptron)
from fraud_detection.models.neural_training import calculate_scores, create_tensors


@pytest.fixture
def tensors():
    """Four transactions with three features. Row 3 has the neighbours 2 and 0."""
    features = numpy.random.default_rng(0).normal(size=(4, 3)).astype("float32")
    graph = TransactionGraph(numpy.array(
        [[-1, -1], [-1, -1], [1, -1], [2, 0]], dtype="int32"))
    return create_tensors(features, graph)


@pytest.mark.parametrize(
    "model_class", [MultilayerPerceptron, GraphSAGE, GraphConvolutionalNetwork])
def test_every_model_gives_one_probability_per_row(model_class, tensors):
    model = model_class(number_of_features=3, hidden_units=8, dropout_rate=0.3)
    scores = calculate_scores(model, tensors, numpy.array([0, 1, 2, 3]))
    assert scores.shape == (4,)
    assert ((scores > 0) & (scores < 1)).all()


def test_only_graph_models_react_to_a_changed_neighbour(tensors):
    torch.manual_seed(0)
    mlp = MultilayerPerceptron(3, 8, 0.3)
    graph_sage = GraphSAGE(3, 8, 0.3)
    row = numpy.array([3])
    mlp_before = calculate_scores(mlp, tensors, row)
    graph_sage_before = calculate_scores(graph_sage, tensors, row)

    # change what row 3 sees from its neighbours, but not row 3 itself
    tensors.neighbour_averages[3] += 5.0
    assert calculate_scores(mlp, tensors, row) == pytest.approx(mlp_before)
    assert calculate_scores(graph_sage, tensors, row) != pytest.approx(graph_sage_before)
