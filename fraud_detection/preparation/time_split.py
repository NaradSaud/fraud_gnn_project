"""Cut the data into three periods without shuffling."""
from dataclasses import dataclass

import numpy
import pandas

from fraud_detection.common import settings
from fraud_detection.common.errors import DataLeakageError


@dataclass
class TimePeriods:
    """Row numbers of each period. The rows themselves are not copied."""
    training_rows: numpy.ndarray       # the models learn from these
    validation_rows: numpy.ndarray     # we choose settings with these
    test_rows: numpy.ndarray           # used once, for the final result


def split_by_time(transactions: pandas.DataFrame) -> TimePeriods:
    """The oldest rows train, the next rows validate, the newest rows test."""
    # Without this check, a forgotten sort would mix past and future silently.
    if not transactions["TransactionDT"].is_monotonic_increasing:
        raise DataLeakageError("Sort the transactions by time before splitting them")

    number_of_rows = len(transactions)
    training_end = round(number_of_rows * settings.TRAINING_SHARE)
    validation_end = round(
        number_of_rows * (settings.TRAINING_SHARE + settings.VALIDATION_SHARE))

    all_rows = numpy.arange(number_of_rows)              # 0, 1, 2, ..., last row
    return TimePeriods(
        training_rows=all_rows[:training_end],
        validation_rows=all_rows[training_end:validation_end],
        test_rows=all_rows[validation_end:],
    )
