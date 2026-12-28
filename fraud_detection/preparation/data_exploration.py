"""Look at the data before making decisions about it."""
import logging

import matplotlib

matplotlib.use("Agg")            # draw into files, no window needed
import matplotlib.pyplot as pyplot  # noqa: E402
import numpy  # noqa: E402
import pandas  # noqa: E402

from fraud_detection.common import settings  # noqa: E402
from fraud_detection.preparation.transaction_table import load_transactions  # noqa: E402

logger = logging.getLogger(__name__)

SECONDS_PER_WEEK = 7 * 24 * 60 * 60


def log_key_facts(transactions: pandas.DataFrame) -> None:
    """Each fact leads to one design decision."""
    # rare fraud -> accuracy is useless, use PR-AUC and class weights
    logger.info("Fraud share: %.2f%%", transactions["isFraud"].mean() * 100)

    # many empty cells -> each model needs a plan for them
    empty_share_per_column = transactions.isna().mean()
    logger.info("Columns more than half empty: %d", (empty_share_per_column > 0.5).sum())

    # a few very busy cards -> we can't link all transactions of a card
    transactions_per_card = transactions["card1"].value_counts()
    logger.info("Transactions per card1 value: highest %s, median %.0f",
                f"{transactions_per_card.max():,}", transactions_per_card.median())


def draw_fraud_share_per_week(transactions: pandas.DataFrame) -> None:
    # // is a division without rest: second 700,000 belongs to week 1
    week_number = transactions["TransactionDT"] // SECONDS_PER_WEEK
    fraud_share_per_week = transactions.groupby(week_number)["isFraud"].mean() * 100

    figure, axis = pyplot.subplots(figsize=(8, 4))
    axis.plot(fraud_share_per_week.index, fraud_share_per_week, marker="o")
    axis.set(xlabel="Week", ylabel="Fraud share (%)", title="Fraud share over time")
    save_figure(figure, "fraud_share_per_week.png")


def draw_amount_by_class(transactions: pandas.DataFrame) -> None:
    figure, axis = pyplot.subplots(figsize=(8, 4))
    for label, name in [(0, "Genuine"), (1, "Fraud")]:
        amounts = transactions.loc[transactions["isFraud"] == label, "TransactionAmt"]
        # log10 because most amounts are small and a few are very large
        axis.hist(numpy.log10(amounts), bins=60, density=True, alpha=0.5, label=name)
    axis.set(xlabel="log10 of the amount", ylabel="Density", title="Amount by class")
    axis.legend()
    save_figure(figure, "amount_by_class.png")


def save_figure(figure, file_name: str) -> None:
    figure_folder = settings.OUTPUT_FOLDER / "figures"
    figure_folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_folder / file_name, dpi=200, bbox_inches="tight")
    pyplot.close(figure)                    # free the memory of the drawing
    logger.info("Saved figure %s", file_name)


def explore() -> None:
    """The stage "explore"."""
    transactions = load_transactions()
    log_key_facts(transactions)
    draw_fraud_share_per_week(transactions)
    draw_amount_by_class(transactions)
