import numpy
import pytest

from fraud_detection.common.errors import DataLeakageError
from fraud_detection.graph.graph_construction import (NO_NEIGHBOUR, TransactionGraph,
                                                      average_over_neighbours,
                                                      check_links_point_to_the_past,
                                                      find_earlier_neighbours,
                                                      remove_double_links, rewire_graph)
from fraud_detection.graph.simple_graph_construction import (
    find_earlier_neighbours_with_loop)


def test_small_example_worked_out_by_hand():
    #            row:            0    1    2    3    4
    link_values = numpy.array(["A", "B", "A", "A", "A"])
    neighbour_table = find_earlier_neighbours(link_values, neighbours_per_key=2)
    assert neighbour_table.tolist() == [[-1, -1], [-1, -1], [0, -1], [2, 0], [3, 2]]


def test_fast_version_equals_loop_version():
    # 2,000 transactions of 50 random cards
    random_generator = numpy.random.default_rng(0)
    link_values = random_generator.integers(0, 50, size=2000)
    numpy.testing.assert_array_equal(
        find_earlier_neighbours(link_values, 5),
        find_earlier_neighbours_with_loop(link_values, 5))


def test_double_links_are_removed():
    first_table, second_table = numpy.array([[4, 2]]), numpy.array([[2, 1]])
    assert remove_double_links(first_table, second_table).tolist() == [[-1, 1]]


def test_future_link_is_refused():
    # row 0 points to row 1, which is in the future
    with pytest.raises(DataLeakageError):
        check_links_point_to_the_past(TransactionGraph(numpy.array([[1], [0]])))


def test_rewiring_keeps_the_number_of_neighbours():
    link_values = numpy.random.default_rng(1).integers(0, 20, size=500)
    graph = TransactionGraph(find_earlier_neighbours(link_values, 5))
    rewired_graph = rewire_graph(graph, random_seed=42)
    numpy.testing.assert_array_equal(
        graph.neighbour_counts, rewired_graph.neighbour_counts)


def test_average_ignores_empty_places():
    graph = TransactionGraph(numpy.array(
        [[NO_NEIGHBOUR, NO_NEIGHBOUR], [0, NO_NEIGHBOUR], [1, 0]]))
    values = numpy.array([[10.0], [20.0], [30.0]])
    assert average_over_neighbours(graph, values).tolist() == [[0.0], [10.0], [15.0]]
