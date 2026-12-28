"""These tests need no MongoDB. They check the functions around it."""
import numpy
import pandas
import pytest

from fraud_detection.common.errors import DataValidationError
from fraud_detection.ingestion.load_csv_to_mongodb import convert_row_to_document
from fraud_detection.ingestion.read_from_mongodb import convert_documents_to_table
from fraud_detection.ingestion.validate_raw_data import separate_bad_rows


@pytest.fixture
def raw_transactions() -> pandas.DataFrame:
    return pandas.DataFrame({
        "TransactionID": [1, 2, 3, 3],
        "isFraud": [0, 1, 0, 0],
        "TransactionDT": [10, 20, 30, 30],
        "TransactionAmt": [9.5, -4.0, 20.0, 20.0],
        "card1": [100, 200, 300, 300],
        "P_emaildomain": ["gmail.com", None, None, None],
    })


def test_bad_rows_are_separated_with_a_reason(raw_transactions):
    good_rows, bad_rows = separate_bad_rows(raw_transactions, "transactions")
    assert good_rows["TransactionID"].tolist() == [1, 3]
    assert "amount is not positive" in bad_rows["reason"].iloc[0]
    assert "ID appears twice" in bad_rows["reason"].iloc[1]


def test_missing_column_stops_the_ingestion(raw_transactions):
    with pytest.raises(DataValidationError, match="card1"):
        separate_bad_rows(raw_transactions.drop(columns="card1"), "transactions")


def test_empty_cells_are_not_stored():
    document = convert_row_to_document(
        {"TransactionID": 7, "amount": 5.0, "device": numpy.nan})
    assert document == {"_id": 7, "TransactionID": 7, "amount": 5.0}


def test_table_survives_the_way_into_the_database_and_back(raw_transactions):
    good_rows, _ = separate_bad_rows(raw_transactions, "transactions")
    documents = [convert_row_to_document(row) for row in good_rows.to_dict("records")]
    for document in documents:
        del document["_id"]

    table = convert_documents_to_table(
        documents, list(raw_transactions.columns), ["P_emaildomain"])
    assert table.columns.tolist() == raw_transactions.columns.tolist()
    assert table["TransactionAmt"].tolist() == [9.5, 20.0]
    assert table["P_emaildomain"].isna().tolist() == [False, True]
