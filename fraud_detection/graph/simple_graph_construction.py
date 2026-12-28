"""First version: a simple loop that is easy to check by hand.

The program uses the faster version in graph_construction.py. This file stays in the
project, because a test compares both versions.
"""
import numpy

NO_NEIGHBOUR = -1


def find_earlier_neighbours_with_loop(link_values, neighbours_per_key: int):
    """For each row, list the most recent earlier rows with the same link value."""
    # Start with a table full of -1, which means "no neighbour here".
    neighbour_table = numpy.full(
        (len(link_values), neighbours_per_key), NO_NEIGHBOUR, dtype="int32")

    # Remembers the last rows of each card, for example {"card A": [0, 2, 3]}
    recent_rows_of_link = {}

    for row_number, link_value in enumerate(link_values):
        recent_rows = recent_rows_of_link.setdefault(link_value, [])

        # Look first: the current row must not become its own neighbour.
        # [::-1] turns the list around, so the newest neighbour comes first.
        neighbour_table[row_number, :len(recent_rows)] = recent_rows[::-1]

        # Then remember the current row for the transactions that come later.
        recent_rows.append(row_number)
        if len(recent_rows) > neighbours_per_key:
            recent_rows.pop(0)               # forget the oldest one
    return neighbour_table
