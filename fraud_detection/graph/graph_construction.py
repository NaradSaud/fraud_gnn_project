"""Build graphs in which every link points to an earlier transaction."""
import logging
from dataclasses import dataclass

import numpy
import pandas

from fraud_detection.common import settings
from fraud_detection.common.errors import DataLeakageError

logger = logging.getLogger(__name__)

NO_NEIGHBOUR = -1


@dataclass
class TransactionGraph:
    """Row i of the table holds the row numbers of the neighbours of transaction i.

    Example with 3 places: [[-1, -1, -1], [0, -1, -1], [1, 0, -1]]
    Transaction 2 has the neighbours 1 and 0. The last place is empty.
    """
    neighbour_table: numpy.ndarray

    @property
    def neighbour_counts(self) -> numpy.ndarray:
        """How many real neighbours each transaction has."""
        return (self.neighbour_table != NO_NEIGHBOUR).sum(axis=1)


def create_link_values(link_columns: pandas.DataFrame, key_name: str) -> numpy.ndarray:
    """Give the same number to all transactions that share every column of the key.

    dropna=False: an empty cell counts as a normal value, so the row is not lost.
    """
    key_columns = settings.LINK_KEYS[key_name]
    return link_columns.groupby(key_columns, dropna=False, sort=False).ngroup().to_numpy()


def find_earlier_neighbours(link_values: numpy.ndarray,
                            neighbours_per_key: int) -> numpy.ndarray:
    """Same result as the loop, but pandas does the work for all rows at once."""
    row_numbers = pandas.Series(numpy.arange(len(link_values)))
    rows_grouped_by_link = row_numbers.groupby(link_values)

    # shift(1) answers: "which row came before me in my group?"
    # shift(2) answers: "and which one before that?"
    neighbour_columns = [
        rows_grouped_by_link.shift(steps_back, fill_value=NO_NEIGHBOUR)
        for steps_back in range(1, neighbours_per_key + 1)
    ]
    return numpy.column_stack(neighbour_columns).astype("int32")


def remove_double_links(first_table: numpy.ndarray,
                        second_table: numpy.ndarray) -> numpy.ndarray:
    """Delete links from the second table that the first table already has."""
    # [:, :, None] and [:, None, :] add an extra dimension. numpy then compares
    # every place of the second table with every place of the first table.
    is_double = (second_table[:, :, None] == first_table[:, None, :]).any(axis=2)
    return numpy.where(is_double, NO_NEIGHBOUR, second_table)


def check_links_point_to_the_past(graph: TransactionGraph) -> None:
    """A link to the same or a later row would be data leakage."""
    row_numbers = numpy.arange(len(graph.neighbour_table))[:, None]
    if (graph.neighbour_table >= row_numbers).any():
        raise DataLeakageError("A link points to the same or a later transaction")


def build_graph(link_columns: pandas.DataFrame, key_names: list[str] | None = None,
                neighbours_per_key: int = settings.NEIGHBOURS_PER_KEY
                ) -> TransactionGraph:
    """Link each transaction to its most recent earlier ones, for each key."""
    combined_table = None
    for key_name in key_names or list(settings.LINK_KEYS):
        link_values = create_link_values(link_columns, key_name)
        neighbour_table = find_earlier_neighbours(link_values, neighbours_per_key)

        if combined_table is None:                       # the first key
            combined_table = neighbour_table
        else:                                            # every further key
            new_links = remove_double_links(combined_table, neighbour_table)
            combined_table = numpy.hstack([combined_table, new_links])

    graph = TransactionGraph(combined_table)
    check_links_point_to_the_past(graph)                 # runs every single time
    logger.info("Built a graph with %s links", f"{graph.neighbour_counts.sum():,}")
    return graph


def rewire_graph(graph: TransactionGraph, random_seed: int) -> TransactionGraph:
    """The control: same number of neighbours, but each one is a random earlier row.

    If GraphSAGE is equally good with these links, the real links carry no information.
    """
    random_generator = numpy.random.default_rng(random_seed)
    row_numbers = numpy.arange(len(graph.neighbour_table))[:, None]

    # A random number from 0 up to (not including) 1, times the row number, gives
    # a row between 0 and the row just before the current one.
    random_share = random_generator.random(graph.neighbour_table.shape)
    random_earlier_rows = (random_share * row_numbers).astype("int32")

    is_real_link = graph.neighbour_table != NO_NEIGHBOUR
    rewired_graph = TransactionGraph(
        numpy.where(is_real_link, random_earlier_rows, NO_NEIGHBOUR))
    check_links_point_to_the_past(rewired_graph)
    return rewired_graph


def average_over_neighbours(graph: TransactionGraph, values: numpy.ndarray,
                            rows_per_part: int = 20_000) -> numpy.ndarray:
    """The mean feature values of each transaction's neighbours (0 if it has none)."""
    averages = numpy.zeros_like(values)

    # All rows at once would need about 10 GB, so work in parts.
    for part_start in range(0, len(values), rows_per_part):
        part = slice(part_start, part_start + rows_per_part)
        neighbour_rows = graph.neighbour_table[part]
        is_real_link = neighbour_rows != NO_NEIGHBOUR

        # An empty place (-1) reads row 0 for a moment ...
        neighbour_values = values[numpy.where(is_real_link, neighbour_rows, 0)]
        # ... and is erased here, because False counts as 0.
        neighbour_values *= is_real_link[:, :, None]

        # maximum(..., 1) avoids a division by zero for rows without neighbours
        number_of_neighbours = numpy.maximum(is_real_link.sum(axis=1), 1)
        averages[part] = neighbour_values.sum(axis=1) / number_of_neighbours[:, None]
    return averages


def log_graph_facts(graph: TransactionGraph, labels: numpy.ndarray,
                    training_rows: numpy.ndarray) -> None:
    """Numbers for the report. The labels come from the training period only."""
    counts = graph.neighbour_counts
    training_table = graph.neighbour_table[training_rows]
    neighbours_of_fraud = training_table[labels[training_rows] == 1]
    neighbours_of_fraud = neighbours_of_fraud[neighbours_of_fraud != NO_NEIGHBOUR]

    logger.info("Average number of neighbours: %.1f", counts.mean())
    logger.info("Transactions without neighbour: %.1f%%", (counts == 0).mean() * 100)
    logger.info("Fraud share among neighbours of fraud: %.1f%%",
                labels[neighbours_of_fraud].mean() * 100)
