"""Read a collection from MongoDB and rebuild the original table."""
import itertools
import logging

import pandas

from fraud_detection.common.errors import DataIngestionError, StageOrderError
from fraud_detection.ingestion.database import COLUMN_LISTS, get_database

logger = logging.getLogger(__name__)

DOCUMENTS_PER_PART = 20_000

# These columns must stay exact whole numbers. All other numbers become float32,
# which needs only half of the memory of the normal float64.
WHOLE_NUMBER_COLUMNS = ["TransactionID", "TransactionDT", "isFraud"]


def convert_documents_to_table(documents: list[dict], all_columns: list[str],
                               text_columns: list[str]) -> pandas.DataFrame:
    """Turn a list of documents into a table with all columns in the right order."""
    # Fields that we left out during ingestion come back as empty cells here.
    table = pandas.DataFrame(documents).reindex(columns=all_columns)

    number_types = {}
    for column in all_columns:
        if column in WHOLE_NUMBER_COLUMNS:
            number_types[column] = "int64"
        elif column not in text_columns:
            number_types[column] = "float32"
    return table.astype(number_types)


def read_collection(collection_name: str) -> pandas.DataFrame:
    """Read all documents in parts.

    590,000 Python dictionaries at once would need far more memory than the final
    table. So each part becomes a small table first, and its dictionaries disappear.
    """
    database = get_database()
    column_list = database[COLUMN_LISTS].find_one({"_id": collection_name})
    if column_list is None:
        raise StageOrderError(
            f"The collection {collection_name} is empty. "
            "Run the ingestion first: python main.py ingest")

    # find({}) means "all documents". The second part hides the field _id,
    # because it is only a copy of TransactionID.
    documents = database[collection_name].find({}, {"_id": False})

    table_parts = []
    for part_of_documents in itertools.batched(documents, DOCUMENTS_PER_PART):
        table_parts.append(convert_documents_to_table(
            list(part_of_documents), column_list["all_columns"],
            column_list["text_columns"]))
        rows_so_far = sum(len(table_part) for table_part in table_parts)
        logger.info("%s: %s rows read", collection_name, f"{rows_so_far:,}")

    if not table_parts:
        raise DataIngestionError(f"The collection {collection_name} has no documents")
    return pandas.concat(table_parts, ignore_index=True)
