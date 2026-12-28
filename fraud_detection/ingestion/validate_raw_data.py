"""Check raw rows before they enter the database."""
import pandas

from fraud_detection.common.errors import DataValidationError

REQUIRED_COLUMNS = {
    "transactions": ["TransactionID", "TransactionDT", "TransactionAmt", "card1",
                     "P_emaildomain"],
    "identities": ["TransactionID"],
}


def check_required_columns(table: pandas.DataFrame, kind_of_table: str) -> None:
    """A missing column is always a full stop. Nobody can guess its values."""
    missing_columns = set(REQUIRED_COLUMNS[kind_of_table]) - set(table.columns)
    if missing_columns:
        raise DataValidationError(
            f"Columns are missing in {kind_of_table}: {sorted(missing_columns)}")


def separate_bad_rows(table: pandas.DataFrame, kind_of_table: str
                      ) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """Return (good rows, bad rows). Bad rows get a column with the reason."""
    check_required_columns(table, kind_of_table)

    # Each rule marks its BAD rows with True.
    # `~(x > 0)` instead of `x <= 0` also catches empty cells.
    rules = {
        "ID is missing": table["TransactionID"].isna(),
        "ID appears twice": table["TransactionID"].duplicated(),
    }
    if kind_of_table == "transactions":
        rules["time is not positive"] = ~(table["TransactionDT"] > 0)
        rules["amount is not positive"] = ~(table["TransactionAmt"] > 0)
    if "isFraud" in table.columns:
        rules["label is not 0 or 1"] = ~table["isFraud"].isin([0, 1])

    # collect all reasons per row, for example "ID is missing; amount is not positive; "
    reasons = pandas.Series("", index=table.index)
    for reason, is_bad in rules.items():
        reasons[is_bad] += reason + "; "

    is_rejected = reasons != ""
    good_rows = table[~is_rejected]
    bad_rows = table[is_rejected].assign(reason=reasons[is_rejected])
    return good_rows, bad_rows
