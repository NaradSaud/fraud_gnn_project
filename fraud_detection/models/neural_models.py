"""Three neural models with the same size. Only their use of the graph differs."""
from dataclasses import dataclass

import torch
from torch import nn

from fraud_detection.graph.graph_construction import NO_NEIGHBOUR


@dataclass
class ModelTensors:
    """All inputs. A tensor is an array that PyTorch can work with.

    The last three stay None for the model without a graph.
    """
    features: torch.Tensor                             # rows x features
    neighbour_averages: torch.Tensor | None = None     # rows x features
    neighbour_table: torch.Tensor | None = None        # rows x places for neighbours
    neighbour_counts: torch.Tensor | None = None       # rows x 1


class MultilayerPerceptron(nn.Module):
    """A simple neural network. It looks only at the transaction itself."""

    def __init__(self, number_of_features: int, hidden_units: int, dropout_rate: float):
        super().__init__()                     # prepares the PyTorch parent class
        # nn.Linear multiplies the inputs with a table of weights and adds a bias.
        self.first_layer = nn.Linear(number_of_features, hidden_units)     # 419 -> 128
        self.second_layer = nn.Linear(hidden_units, hidden_units)          # 128 -> 128
        self.output_layer = nn.Linear(hidden_units, 1)                     # 128 -> 1
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, rows: torch.Tensor, tensors: ModelTensors) -> torch.Tensor:
        """PyTorch calls this when you write model(rows, tensors)."""
        # relu turns negative numbers into 0. Without it, several layers would
        # be no better than one.
        hidden = self.dropout(torch.relu(self.first_layer(tensors.features[rows])))
        hidden = self.dropout(torch.relu(self.second_layer(hidden)))
        # the result has the shape (batch, 1). squeeze(1) makes it (batch,)
        return self.output_layer(hidden).squeeze(1)


class GraphSAGE(nn.Module):
    """Uses separate weights for the transaction and for its neighbours."""

    def __init__(self, number_of_features: int, hidden_units: int, dropout_rate: float):
        super().__init__()
        # "own" = the transaction itself, "neighbours" = the average of its neighbours
        self.first_own = nn.Linear(number_of_features, hidden_units)
        self.first_neighbours = nn.Linear(number_of_features, hidden_units, bias=False)
        self.second_own = nn.Linear(hidden_units, hidden_units)
        self.second_neighbours = nn.Linear(hidden_units, hidden_units, bias=False)
        self.output_layer = nn.Linear(hidden_units, 1)
        self.dropout = nn.Dropout(dropout_rate)

    def apply_first_layer(self, rows, tensors):
        own_part = self.first_own(tensors.features[rows])
        neighbour_part = self.first_neighbours(tensors.neighbour_averages[rows])
        return self.dropout(torch.relu(own_part + neighbour_part))

    def forward(self, rows: torch.Tensor, tensors: ModelTensors) -> torch.Tensor:
        # Layer 1. The second layer needs the result for the neighbours too,
        # so the first layer runs twice: for this batch and for its neighbours.
        own_hidden = self.apply_first_layer(rows, tensors)
        neighbour_hidden, is_real_link = apply_to_neighbours(
            self.apply_first_layer, rows, tensors)

        # The average over the real neighbours. clamp(min=1) avoids dividing by zero.
        number_of_neighbours = is_real_link.sum(dim=1).clamp(min=1)
        neighbour_average = neighbour_hidden.sum(dim=1) / number_of_neighbours

        # Layer 2 combines the own part with the average of the neighbours.
        hidden = torch.relu(
            self.second_own(own_hidden) + self.second_neighbours(neighbour_average))
        return self.output_layer(self.dropout(hidden)).squeeze(1)


class GraphConvolutionalNetwork(nn.Module):
    """Averages the transaction together with its neighbours, with shared weights.

    The transaction is only one voice among up to eleven. Its own features get
    diluted, and this explains the weak results of this model.
    """

    def __init__(self, number_of_features: int, hidden_units: int, dropout_rate: float):
        super().__init__()
        self.first_layer = nn.Linear(number_of_features, hidden_units)
        self.second_layer = nn.Linear(hidden_units, hidden_units)
        self.output_layer = nn.Linear(hidden_units, 1)
        self.dropout = nn.Dropout(dropout_rate)

    def apply_first_layer(self, rows, tensors):
        # average * count = sum. Add the own features, then divide by count + 1.
        number_of_neighbours = tensors.neighbour_counts[rows]
        neighbour_sum = tensors.neighbour_averages[rows] * number_of_neighbours
        average_with_self = (
            (tensors.features[rows] + neighbour_sum) / (number_of_neighbours + 1))
        return self.dropout(torch.relu(self.first_layer(average_with_self)))

    def forward(self, rows: torch.Tensor, tensors: ModelTensors) -> torch.Tensor:
        own_hidden = self.apply_first_layer(rows, tensors)
        neighbour_hidden, is_real_link = apply_to_neighbours(
            self.apply_first_layer, rows, tensors)

        number_with_self = is_real_link.sum(dim=1) + 1
        average_with_self = (own_hidden + neighbour_hidden.sum(dim=1)) / number_with_self
        hidden = self.dropout(torch.relu(self.second_layer(average_with_self)))
        return self.output_layer(hidden).squeeze(1)


def apply_to_neighbours(layer_function, rows, tensors):
    """Run one layer on all neighbours of the batch and erase the empty places.

    Example of the shapes with a batch of 2,048 and 10 places for neighbours:
      neighbour_rows       2048 x 10
      flat_neighbour_rows  20480              one long list, so one call is enough
      neighbour_hidden     2048 x 10 x 128    folded back
      is_real_link         2048 x 10 x 1      True or False for each place
    """
    neighbour_rows = tensors.neighbour_table[rows]
    is_real_link = (neighbour_rows != NO_NEIGHBOUR).unsqueeze(2)

    # clamp(min=0) turns the empty places (-1) into row 0, because -1 would mean
    # "the last row". The multiplication at the end erases them again.
    flat_neighbour_rows = neighbour_rows.clamp(min=0).reshape(-1)
    neighbour_hidden = layer_function(flat_neighbour_rows, tensors)
    neighbour_hidden = neighbour_hidden.reshape(*neighbour_rows.shape, -1)
    return neighbour_hidden * is_real_link, is_real_link
