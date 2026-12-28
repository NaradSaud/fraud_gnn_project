"""Train each model once and look at the result. Not part of the final numbers."""
import logging

from fraud_detection.evaluation.measures import evaluate_model
from fraud_detection.models.table_models import (train_logistic_regression,
                                                 train_random_forest, train_xgboost)
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def log_result(model_name: str, trained_model, prepared_data: PreparedData) -> None:
    measures = evaluate_model(trained_model, prepared_data)
    logger.info("%s: PR-AUC %.3f, trained in %.0f seconds", model_name,
                measures["precision_recall_auc"], trained_model.training_seconds)


def check_table_models(prepared_data: PreparedData) -> None:
    """The stage "check-tables"."""
    log_result("Logistic Regression",
               train_logistic_regression(prepared_data), prepared_data)
    log_result("Random Forest",
               train_random_forest(prepared_data, RANDOM_SEED), prepared_data)
    log_result("XGBoost",
               train_xgboost(prepared_data, RANDOM_SEED, maximum_depth=8,
                             learning_rate=0.05), prepared_data)
