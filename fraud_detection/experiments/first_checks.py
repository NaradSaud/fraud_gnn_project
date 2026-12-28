"""Train each model once and look at the result. Not part of the final numbers."""
import logging

from fraud_detection.evaluation.measures import evaluate_model
from fraud_detection.graph.graph_construction import (build_graph, log_graph_facts,
                                                      rewire_graph)
from fraud_detection.models.neural_models import (GraphConvolutionalNetwork, GraphSAGE,
                                                  MultilayerPerceptron)
from fraud_detection.models.neural_training import create_tensors, train_neural_model
from fraud_detection.models.table_models import (train_logistic_regression,
                                                 train_random_forest, train_xgboost)
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def log_result(model_name: str, trained_model, prepared_data: PreparedData) -> None:
    measures = evaluate_model(trained_model, prepared_data)
    logger.info("%s: PR-AUC %.3f, trained in %.0f seconds", model_name,
                measures["precision_recall_auc"], trained_model.training_seconds)


def check_table_models(prepared_data: PreparedData) -> None:
    """The stage "check-tables"."""
    log_result("Logistic Regression",
               train_logistic_regression(prepared_data), prepared_data)
    log_result("Random Forest",
               train_random_forest(prepared_data, RANDOM_SEED), prepared_data)
    log_result("XGBoost",
               train_xgboost(prepared_data, RANDOM_SEED, maximum_depth=8,
                             learning_rate=0.05), prepared_data)


def check_neural_models(prepared_data: PreparedData) -> None:
    """The stage "check-networks": the model without a graph comes first."""
    real_graph = build_graph(prepared_data.link_columns)
    log_graph_facts(real_graph, prepared_data.labels, prepared_data.periods.training_rows)

    # name, model, graph
    checks = [
        ("MLP, no graph", MultilayerPerceptron, None),
        ("GraphSAGE, real links", GraphSAGE, real_graph),
        ("GraphSAGE, random links", GraphSAGE, rewire_graph(real_graph, RANDOM_SEED)),
        ("GCN, real links", GraphConvolutionalNetwork, real_graph),
    ]
    for model_name, model_class, graph in checks:
        logger.info("Training %s", model_name)
        tensors = create_tensors(prepared_data.scaled_features, graph)
        trained_model = train_neural_model(
            model_class, prepared_data, tensors, RANDOM_SEED,
            hidden_units=128, learning_rate=0.003)
        log_result(model_name, trained_model, prepared_data)
