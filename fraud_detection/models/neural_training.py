"""Train any of the neural models in the same way."""
import copy
import logging
import math
import time

import numpy
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from fraud_detection.common import settings
from fraud_detection.common.errors import ModelTrainingError
from fraud_detection.graph.graph_construction import (TransactionGraph,
                                                      average_over_neighbours)
from fraud_detection.models.neural_models import ModelTensors
from fraud_detection.models.trained_model import TrainedModel
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

ROWS_PER_SCORING_BATCH = 8192


def create_tensors(scaled_features: numpy.ndarray,
                   graph: TransactionGraph | None = None) -> ModelTensors:
    """Turn the numpy arrays into PyTorch tensors."""
    # Some amounts are extremely large. Limit all values to the range -10 to 10,
    # so that a few of them can't dominate the training.
    limit = settings.LARGEST_SCALED_VALUE
    clipped_features = numpy.clip(scaled_features, -limit, limit)
    if graph is None:
        return ModelTensors(features=torch.from_numpy(clipped_features))

    # The neighbour averages never change, so calculate them only once.
    neighbour_averages = average_over_neighbours(graph, clipped_features)
    neighbour_counts = graph.neighbour_counts.astype("float32")[:, None]
    return ModelTensors(
        features=torch.from_numpy(clipped_features),
        neighbour_averages=torch.from_numpy(neighbour_averages),
        neighbour_table=torch.from_numpy(graph.neighbour_table).long(),
        neighbour_counts=torch.from_numpy(neighbour_counts),
    )


def calculate_scores(model: nn.Module, tensors: ModelTensors,
                     rows: numpy.ndarray) -> numpy.ndarray:
    """Fraud probabilities for the given rows, without learning anything."""
    model.eval()                      # switches dropout off
    score_parts = []
    with torch.no_grad():             # don't prepare gradients: faster, less memory
        for batch_rows in torch.from_numpy(rows).split(ROWS_PER_SCORING_BATCH):
            raw_scores = model(batch_rows, tensors)
            # sigmoid turns any number into a probability between 0 and 1
            score_parts.append(torch.sigmoid(raw_scores))
    return torch.cat(score_parts).numpy()


def train_one_epoch(model, tensors, label_tensor, training_rows, optimizer,
                    loss_function) -> float:
    """Show every training transaction to the model once. Return the average loss."""
    model.train()                                      # switches dropout on
    # a new random order in every epoch, but only inside the training period
    shuffled_rows = training_rows[torch.randperm(len(training_rows))]

    total_loss = 0.0
    for batch_rows in shuffled_rows.split(settings.BATCH_SIZE):
        optimizer.zero_grad()                          # 1. forget the old gradients
        raw_scores = model(batch_rows, tensors)        # 2. predict
        loss = loss_function(raw_scores, label_tensor[batch_rows])   # 3. compare
        loss.backward()                                # 4. find the gradients
        optimizer.step()                               # 5. improve the weights
        total_loss += loss.item() * len(batch_rows)

    average_loss = total_loss / len(training_rows)
    if not math.isfinite(average_loss):
        # "nan" would spread through all weights, so stop at once
        raise ModelTrainingError(
            "The loss is not a number. Check the features for empty or huge values, "
            "or use a smaller learning rate.")
    return average_loss


def train_neural_model(model_class, prepared_data: PreparedData, tensors: ModelTensors,
                       random_seed: int, hidden_units: int,
                       learning_rate: float) -> TrainedModel:
    """Train until validation PR-AUC stops improving, then return the best model."""
    # the same seed gives the same start weights and the same shuffling
    torch.manual_seed(random_seed)
    model = model_class(tensors.features.shape[1], hidden_units, settings.DROPOUT_RATE)

    # Adam decides how much each weight changes in one step
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=settings.WEIGHT_DECAY)
    # pos_weight: an error on a fraud counts 27.4 times
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(prepared_data.fraud_weight))

    periods = prepared_data.periods
    label_tensor = torch.from_numpy(prepared_data.labels.astype("float32"))
    training_rows = torch.from_numpy(periods.training_rows)
    validation_labels = prepared_data.labels[periods.validation_rows]

    best_validation_result = -1.0
    best_weights = None
    epochs_without_improvement = 0
    start_time = time.perf_counter()

    for epoch in range(1, settings.MAXIMUM_EPOCHS + 1):
        average_loss = train_one_epoch(
            model, tensors, label_tensor, training_rows, optimizer, loss_function)

        # how good is the model now, on data that it doesn't learn from?
        validation_scores = calculate_scores(model, tensors, periods.validation_rows)
        validation_result = average_precision_score(validation_labels, validation_scores)
        logger.info("epoch %2d | loss %.4f | validation PR-AUC %.4f",
                    epoch, average_loss, validation_result)

        if validation_result > best_validation_result:
            best_validation_result = validation_result
            # deepcopy, because the weights continue to change in the next epoch
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == settings.PATIENCE_IN_EPOCHS:
                logger.info("No improvement for %d epochs, stopping",
                            settings.PATIENCE_IN_EPOCHS)
                break

    training_seconds = time.perf_counter() - start_time
    model.load_state_dict(best_weights)       # go back to the best epoch

    def score_rows(rows):
        return calculate_scores(model, tensors, rows)

    details = {"number_of_epochs": epoch, "hidden_units": hidden_units,
               "learning_rate": learning_rate}
    return TrainedModel(model, score_rows, training_seconds, details)
