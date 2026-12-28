"""Data ingestion: read the CSV files in parts and store every row in MongoDB."""
import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas
from pandas.api.types import is_numeric_dtype
from pymongo import ReplaceOne
from pymongo.errors import BulkWriteError

from fraud_detection.common import settings
from fraud_detection.common.errors import DataIngestionError, DataValidationError
from fraud_detection.common.retry import retry
from fraud_detection.ingestion.database import (COLUMN_LISTS, IDENTITIES,
                                                INGESTION_RUNS, REJECTED_ROWS,
                                                TEMPORARY_ERRORS, TRANSACTIONS,
                                                get_database)
from fraud_detection.ingestion.find_files import find_file
from fraud_detection.ingestion.validate_raw_data import separate_bad_rows

logger = logging.getLogger(__name__)


def calculate_fingerprint(file_path: Path) -> str:
    """A short text that changes when even one letter of the file changes."""
    with file_path.open("rb") as open_file:
        return hashlib.file_digest(open_file, "sha256").hexdigest()


def convert_row_to_document(row: dict) -> dict:
    """Turn one table row into one MongoDB document.

    Empty cells are left out. More than 200 columns are mostly empty, so this saves
    a lot of space. `_id` is the primary key of MongoDB. We use the TransactionID,
    so the same transaction can never be stored twice.
    """
    document = {
        column: value for column, value in row.items() if pandas.notna(value)}
    document["_id"] = document["TransactionID"]
    return document


@retry(TEMPORARY_ERRORS)
def save_documents(collection_name: str, documents: list[dict]) -> None:
    """Write many documents in one trip. One trip per row would take hours.

    ReplaceOne with upsert=True means: replace the document if the _id exists,
    otherwise insert it. So the same batch can be written twice without damage,
    and this makes @retry safe.
    """
    operations = [
        ReplaceOne({"_id": document["_id"]}, document, upsert=True)
        for document in documents]
    try:
        get_database()[collection_name].bulk_write(operations, ordered=False)
    except BulkWriteError as error:
        first_problem = error.details["writeErrors"][0]["errmsg"]
        raise DataIngestionError(
            f"MongoDB refused rows of {collection_name}: {first_problem}") from error


def save_rejected_rows(collection_name: str, bad_rows: pandas.DataFrame) -> None:
    """Keep bad rows with the reason, so somebody can look at them later."""
    if bad_rows.empty:
        return
    documents = [
        {"collection": collection_name, "rejected_at": datetime.now(UTC),
         "reason": row["reason"],
         # the row is stored as text, because its values may be broken
         "row": {column: str(value) for column, value in row.items()
                 if pandas.notna(value)}}
        for row in bad_rows.to_dict("records")]
    get_database()[REJECTED_ROWS].insert_many(documents)


class ColumnCollector:
    """Remembers all columns and which of them contain text.

    MongoDB doesn't store the order of table columns, and we leave empty cells out.
    So we need this list to rebuild exactly the same table later.
    """

    def __init__(self):
        self.all_columns = []
        self.text_columns = set()

    def add(self, table: pandas.DataFrame) -> None:
        self.all_columns = list(table.columns)
        for column in table.columns:
            if not is_numeric_dtype(table[column]):
                self.text_columns.add(column)

    def save(self, collection_name: str) -> None:
        get_database()[COLUMN_LISTS].replace_one(
            {"_id": collection_name},
            {"_id": collection_name, "all_columns": self.all_columns,
             "text_columns": sorted(self.text_columns)},
            upsert=True)


def store_file_in_parts(file_path: Path, collection_name: str, kind_of_table: str,
                        row_limit: int | None) -> dict:
    """Read, check and store one part after the other. Returns the row counts."""
    column_collector = ColumnCollector()
    counts = {"rows_read": 0, "rows_saved": 0, "rows_rejected": 0}

    # chunksize makes read_csv return small tables one by one.
    # The computer never needs memory for the whole file.
    table_parts = pandas.read_csv(
        file_path, chunksize=settings.ROWS_PER_DATABASE_BATCH, nrows=row_limit)

    for part_number, table_part in enumerate(table_parts, start=1):
        # Kaggle's file with new identities uses "id-01" instead of "id_01"
        table_part = table_part.rename(columns=lambda name: name.replace("-", "_"))

        good_rows, bad_rows = separate_bad_rows(table_part, kind_of_table)
        documents = [
            convert_row_to_document(row) for row in good_rows.to_dict("records")]
        if documents:
            save_documents(collection_name, documents)
        save_rejected_rows(collection_name, bad_rows)
        column_collector.add(table_part)

        counts["rows_read"] += len(table_part)
        counts["rows_saved"] += len(good_rows)
        counts["rows_rejected"] += len(bad_rows)
        if part_number % 20 == 0:           # not every part, or the log gets too long
            logger.info("%s: %s rows stored", collection_name,
                        f"{counts['rows_saved']:,}")

    column_collector.save(collection_name)
    return counts


def check_result(collection_name: str, counts: dict) -> None:
    """Trust, but verify: compare our counts with what MongoDB really contains."""
    if counts["rows_read"] == 0:
        raise DataValidationError(f"The file for {collection_name} has no rows")

    rejected_share = counts["rows_rejected"] / counts["rows_read"]
    if rejected_share > settings.MAXIMUM_REJECTED_SHARE:
        raise DataValidationError(
            f"{rejected_share:.1%} of the rows for {collection_name} are bad. "
            f"Look at the collection {REJECTED_ROWS}")

    documents_in_database = get_database()[collection_name].count_documents({})
    if documents_in_database < counts["rows_saved"]:
        raise DataIngestionError(
            f"{collection_name} has {documents_in_database} documents, "
            f"but {counts['rows_saved']} were saved")


def ingest_file(file_name: str, collection_name: str, kind_of_table: str,
                row_limit: int | None = None) -> bool:
    """Store one file. Returns False if exactly this file was stored before."""
    file_path = find_file(file_name)
    run_history = get_database()[INGESTION_RUNS]
    run_id = f"{collection_name}:{calculate_fingerprint(file_path)}:{row_limit}"

    if run_history.find_one({"_id": run_id, "status": "finished"}):
        logger.info("%s is already in MongoDB, nothing to do", file_name)
        return False

    # Write down that the run started. If the computer crashes, the status stays
    # "running" and the next start repeats the work.
    run_record = {"_id": run_id, "file": file_name, "collection": collection_name,
                  "status": "running", "started_at": datetime.now(UTC)}
    run_history.replace_one({"_id": run_id}, run_record, upsert=True)
    logger.info("Storing %s in the collection %s", file_name, collection_name)

    try:
        counts = store_file_in_parts(
            file_path, collection_name, kind_of_table, row_limit)
        check_result(collection_name, counts)
    except Exception as error:
        # save the reason in the history, then let the error continue upwards
        run_history.update_one({"_id": run_id}, {"$set": {
            "status": "failed", "error": str(error)}})
        raise

    run_history.update_one({"_id": run_id}, {"$set": {
        "status": "finished", "finished_at": datetime.now(UTC), **counts}})
    logger.info("%s finished: %s", file_name, counts)
    return True


def delete_old_copies() -> None:
    """New data makes the saved copies on disk wrong, so remove them."""
    for file_name in ["transactions.parquet", "prepared_data.joblib"]:
        old_file = settings.OUTPUT_FOLDER / file_name
        if old_file.exists():
            old_file.unlink()
            logger.warning("Deleted the old copy %s", old_file)


def ingest_training_data() -> None:
    """The stage "ingest": both training files, then an index for fast time queries."""
    if settings.DATA_SOURCE == "csv":
        logger.info("DATA_SOURCE is csv, so MongoDB is not used")
        return

    transactions_are_new = ingest_file(
        "train_transaction.csv", TRANSACTIONS, "transactions",
        row_limit=settings.QUICK_ROWS or None)
    identities_are_new = ingest_file("train_identity.csv", IDENTITIES, "identities")

    # An index is like the index of a book: MongoDB finds a time without
    # reading every document. Creating it a second time does nothing.
    get_database()[TRANSACTIONS].create_index("TransactionDT")

    if transactions_are_new or identities_are_new:
        delete_old_copies()
