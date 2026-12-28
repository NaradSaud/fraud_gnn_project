"""Experiments E1, E2, E2b and E3: train every model with every seed."""
import logging
import time

from fraud_detection.common import settings
from fraud_detection.experiments.hyperparameter_tuning import load_best_settings
from fraud_detection.experiments.run_storage import (FailedRuns, find_missing_seeds,
                                                     save_run)
from fraud_detection.graph.graph_construction import build_graph, rewire_graph
from fraud_detection.models.neural_models import (GraphConvolutionalNetwork, GraphSAGE,
                                                  MultilayerPerceptron)
from fraud_detection.models.neural_training import create_tensors, train_neural_model
from fraud_detection.models.table_models import (train_logistic_regression,
                                                 train_random_forest, train_xgboost)
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

FIRST_SEED = settings.RANDOM_SEEDS[0]
SEEDS_FOR_GRAPH_DESIGNS = [FIRST_SEED]     # use all three seeds if you have time


def run_table_model(model_name: str, train_with_seed, prepared_data: PreparedData,
                    failed_runs: FailedRuns,
                    random_seeds: list[int] = settings.RANDOM_SEEDS) -> None:
    """`train_with_seed` is a function that receives a seed and returns a model."""
    for random_seed in find_missing_seeds(model_name, random_seeds):
        with failed_runs.continue_after_error(f"{model_name}, seed {random_seed}"):
            logger.info("Training %s with seed %d", model_name, random_seed)
            save_run(model_name, random_seed, train_with_seed(random_seed), prepared_data)


def run_neural_model(model_name: str, model_class, network_settings: dict,
                     prepared_data: PreparedData, failed_runs: FailedRuns,
                     create_graph=None,
                     random_seeds: list[int] = settings.RANDOM_SEEDS) -> None:
    """`create_graph` is a function, so no graph is built when all runs exist."""
    missing_seeds = find_missing_seeds(model_name, random_seeds)
    if not missing_seeds:
        logger.info("%s is complete, skipping", model_name)
        return

    with failed_runs.continue_after_error(model_name):
        # the time to build the graph belongs to the cost of a GNN
        start_time = time.perf_counter()
        graph = create_graph() if create_graph else None
        tensors = create_tensors(prepared_data.scaled_features, graph)
        preparation_seconds = time.perf_counter() - start_time

        for random_seed in missing_seeds:
            logger.info("Training %s with seed %d", model_name, random_seed)
            trained_model = train_neural_model(
                model_class, prepared_data, tensors, random_seed, **network_settings)
            save_run(model_name, random_seed, trained_model, prepared_data,
                     preparation_seconds)


def run_main_comparison(prepared_data: PreparedData) -> None:
    """The stage "compare"."""
    best_settings = load_best_settings()
    failed_runs = FailedRuns()

    # ---------------------------------------------------------- table models
    # lambda creates a small function without a name. Logistic Regression gives the
    # same result every time, so it ignores the seed and runs once.
    run_table_model("logistic_regression",
                    lambda random_seed: train_logistic_regression(prepared_data),
                    prepared_data, failed_runs, random_seeds=[FIRST_SEED])
    run_table_model("random_forest",
                    lambda random_seed: train_random_forest(prepared_data, random_seed),
                    prepared_data, failed_runs)
    run_table_model("xgboost",
                    lambda random_seed: train_xgboost(
                        prepared_data, random_seed, **best_settings["xgboost"]),
                    prepared_data, failed_runs)

    # ---------------------------------------------------------- neural models
    def create_real_graph():
        return build_graph(prepared_data.link_columns)

    run_neural_model("multilayer_perceptron", MultilayerPerceptron,
                     best_settings["multilayer_perceptron"], prepared_data, failed_runs)
    run_neural_model("graph_sage_real_links", GraphSAGE, best_settings["graph_sage"],
                     prepared_data, failed_runs, create_real_graph)
    # GCN was not tuned itself. It takes the settings of GraphSAGE.
    run_neural_model("graph_convolutional_network", GraphConvolutionalNetwork,
                     best_settings["graph_sage"], prepared_data, failed_runs,
                     create_real_graph)

    # Each seed gets its own random links, so the graph is built inside the loop.
    for random_seed in settings.RANDOM_SEEDS:
        run_neural_model(
            "graph_sage_random_links", GraphSAGE, best_settings["graph_sage"],
            prepared_data, failed_runs,
            create_graph=lambda seed=random_seed: rewire_graph(create_real_graph(), seed),
            random_seeds=[random_seed])

    failed_runs.raise_if_any()


def run_graph_designs(prepared_data: PreparedData) -> None:
    """The stage "graph-designs" (E2b): does the result depend on the graph design?"""
    graph_designs = {
        "graph_sage_2_neighbours": {"neighbours_per_key": 2},
        "graph_sage_10_neighbours": {"neighbours_per_key": 10},
        "graph_sage_card_identity_only": {"key_names": ["card_identity"]},
        "graph_sage_card_and_email_only": {"key_names": ["card_and_email"]},
    }
    best_settings = load_best_settings()
    failed_runs = FailedRuns()
    for model_name, design in graph_designs.items():
        run_neural_model(
            model_name, GraphSAGE, best_settings["graph_sage"], prepared_data,
            failed_runs,
            create_graph=lambda design=design: build_graph(
                prepared_data.link_columns, **design),
            random_seeds=SEEDS_FOR_GRAPH_DESIGNS)
    failed_runs.raise_if_any()
