"""Get one joined table: one row per transaction, oldest transaction first."""
import logging

import pandas

from fraud_detection.common import settings
from fraud_detection.common.errors import ConfigurationError, DataValidationError
from fraud_detection.ingestion.database import IDENTITIES, TRANSACTIONS
from fraud_detection.ingestion.find_files import find_file
from fraud_detection.ingestion.read_from_mongodb import (WHOLE_NUMBER_COLUMNS,
                                                         read_collection)

logger = logging.getLogger(__name__)


def read_csv_with_small_numbers(file_name: str,
                                row_limit: int | None = None) -> pandas.DataFrame:
    """Read a CSV file directly. Used on Kaggle, where MongoDB is not available."""
    table = pandas.read_csv(find_file(file_name), nrows=row_limit)
    number_columns = table.select_dtypes("number").columns
    columns_to_shrink = number_columns.difference(WHOLE_NUMBER_COLUMNS)
    return table.astype({column: "float32" for column in columns_to_shrink})


def read_raw_tables() -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """Read both raw tables from the source that is chosen in the .env file.

    The rest of the program doesn't know where the data came from.
    """
    if settings.DATA_SOURCE == "mongodb":
        return read_collection(TRANSACTIONS), read_collection(IDENTITIES)
    if settings.DATA_SOURCE == "csv":
        return (read_csv_with_small_numbers("train_transaction.csv",
                                            settings.QUICK_ROWS or None),
                read_csv_with_small_numbers("train_identity.csv"))
    raise ConfigurationError(
        f"DATA_SOURCE must be mongodb or csv, not {settings.DATA_SOURCE!r}")


def join_and_sort(transactions: pandas.DataFrame,
                  identities: pandas.DataFrame) -> pandas.DataFrame:
    # how="left": keep every transaction, also those without identity data.
    # validate="one_to_one": stop if an ID appears twice on one of the sides.
    joined_table = transactions.merge(
        identities, on="TransactionID", how="left", validate="one_to_one")
    if len(joined_table) != len(transactions):
        raise DataValidationError("The join changed the number of transactions")

    # MongoDB gives no promise about the order, so always sort here.
    # The ID decides when two transactions have exactly the same time.
    joined_table = joined_table.sort_values(["TransactionDT", "TransactionID"])
    return joined_table.reset_index(drop=True)      # row numbers 0, 1, 2, ...


def load_transactions() -> pandas.DataFrame:
    """Return the joined table. The first call saves a copy, later calls are fast."""
    saved_copy = settings.OUTPUT_FOLDER / "transactions.parquet"
    if saved_copy.exists():
        logger.info("Reading the saved copy %s", saved_copy)
        return pandas.read_parquet(saved_copy)

    transactions, identities = read_raw_tables()
    joined_table = join_and_sort(transactions, identities)
    logger.info("Joined table: %s rows, %d columns",
                f"{len(joined_table):,}", joined_table.shape[1])

    saved_copy.parent.mkdir(parents=True, exist_ok=True)
    joined_table.to_parquet(saved_copy)
    return joined_table
