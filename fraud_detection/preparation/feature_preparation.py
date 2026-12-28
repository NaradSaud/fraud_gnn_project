"""Turn raw columns into features.

The class has two kinds of functions:
  learn_...   looks at the training period and remembers numbers
  create/scale  uses these remembered numbers, and never learns anything new
This separation is the protection against data leakage. It also lets us save the
object and prepare new transactions later in exactly the same way.
"""
import logging

import numpy
import pandas
from pandas.api.types import is_numeric_dtype

from fraud_detection.common import settings
from fraud_detection.common.errors import DataValidationError

logger = logging.getLogger(__name__)

# The ID says nothing about fraud, the time would let models memorise periods,
# and isFraud is the answer.
COLUMNS_THAT_ARE_NOT_FEATURES = ["TransactionID", "TransactionDT", "isFraud"]


class FeaturePreparation:

    def learn_from_training(self, training_table: pandas.DataFrame) -> None:
        """Learn everything that is needed. Give this function ONLY training rows."""
        self.learn_columns(training_table)
        self.learn_text_frequencies(training_table)
        self.learn_scaling(self.create_features(training_table))
        logger.info("Learned %d features from %s training rows",
                    len(self.feature_columns), f"{len(training_table):,}")

    # ------------------------------------------------------------ learning
    def learn_columns(self, training_table: pandas.DataFrame) -> None:
        """Keep the columns that have enough filled cells."""
        possible_features = training_table.drop(
            columns=COLUMNS_THAT_ARE_NOT_FEATURES, errors="ignore")
        empty_share = possible_features.isna().mean()
        is_filled_enough = empty_share <= settings.MAXIMUM_EMPTY_SHARE
        self.feature_columns = empty_share[is_filled_enough].index.tolist()

    def learn_text_frequencies(self, training_table: pandas.DataFrame) -> None:
        """Count how often each text value appears, for example gmail.com -> 0.39."""
        self.frequencies_of_column = {}
        for column in self.feature_columns:
            if not is_numeric_dtype(training_table[column]):
                text_values = training_table[column].fillna("missing")
                self.frequencies_of_column[column] = (
                    text_values.value_counts(normalize=True).to_dict())

    def learn_scaling(self, training_features: pandas.DataFrame) -> None:
        """Remember the median, mean and standard deviation of each column."""
        self.medians = training_features.median()
        filled_features = training_features.fillna(self.medians)
        self.means = filled_features.mean()
        # a column with one single value has deviation 0: divide it by 1 instead
        self.deviations = filled_features.std().replace(0, 1)

    # ------------------------------------------------------------ using
    def create_features(self, table: pandas.DataFrame) -> pandas.DataFrame:
        """Features for XGBoost. Empty cells stay empty, XGBoost can handle them."""
        missing_columns = set(self.feature_columns) - set(table.columns)
        if missing_columns:
            raise DataValidationError(
                f"The table has no columns {sorted(missing_columns)[:5]}")

        features = table[self.feature_columns].copy()
        for column, frequencies in self.frequencies_of_column.items():
            text_values = features[column].fillna("missing")
            # map() replaces each text with its frequency.
            # A text that training never saw is not in the list and becomes 0.
            encoded_values = text_values.map(frequencies).fillna(0)
            features[column] = encoded_values.astype("float32")
        return features

    def scale(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Features for the other models: no empty cells, mean 0, deviation 1."""
        filled_features = features.fillna(self.medians)
        scaled_features = (filled_features - self.means) / self.deviations
        return scaled_features.to_numpy(dtype="float32")
