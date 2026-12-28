"""Turn the saved runs into the tables and figures of the report."""
import logging

import matplotlib.pyplot as pyplot
import pandas
from sklearn.metrics import PrecisionRecallDisplay

from fraud_detection.common import settings
from fraud_detection.experiments.run_storage import load_all_results, load_test_scores
from fraud_detection.preparation.data_exploration import save_figure
from fraud_detection.preparation.prepared_data import PreparedData

logger = logging.getLogger(__name__)

# name in the files -> name in the figures
MAIN_MODELS = {
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "multilayer_perceptron": "MLP (no graph)",
    "graph_sage_real_links": "GraphSAGE (real links)",
    "graph_sage_random_links": "GraphSAGE (random links)",
    "logistic_regression": "Logistic Regression",
    "graph_convolutional_network": "GCN (real links)",
}


def create_summary_table() -> pandas.DataFrame:
    """One line per model: the mean over the seeds, and how much the seeds differ."""
    results = load_all_results()
    # all runs of one model form a group
    grouped_results = results.groupby("model_name")
    summary = grouped_results[[
        "precision_recall_auc", "roc_auc", "precision", "recall", "f1",
        "precision_recall_auc_seen_cards", "precision_recall_auc_new_cards",
        "training_seconds", "scoring_milliseconds_per_1000"]].mean()
    # insert(position, name, values) adds a column at a certain place
    summary.insert(0, "number_of_seeds", grouped_results.size())
    summary.insert(
        2, "standard_deviation", grouped_results["precision_recall_auc"].std())
    return summary.sort_values("precision_recall_auc", ascending=False)


def draw_model_comparison(summary: pandas.DataFrame, share_without_skill: float) -> None:
    # iloc[::-1] turns the order around, because barh draws from bottom to top
    main_results = summary[summary.index.isin(MAIN_MODELS)].iloc[::-1]
    figure, axis = pyplot.subplots(figsize=(8, 4))
    axis.barh([MAIN_MODELS[name] for name in main_results.index],
              main_results["precision_recall_auc"],
              xerr=main_results["standard_deviation"].fillna(0))
    # a dashed line for a model without any skill
    axis.axvline(share_without_skill, linestyle="--", color="grey")
    axis.set(xlabel="Test PR-AUC (mean and standard deviation over the seeds)")
    save_figure(figure, "model_comparison.png")


def draw_precision_recall_curves(prepared_data: PreparedData) -> None:
    test_labels = prepared_data.labels[prepared_data.periods.test_rows]
    figure, axis = pyplot.subplots(figsize=(7, 6))
    for model_name, readable_name in MAIN_MODELS.items():
        saved_scores = load_test_scores(model_name)
        if saved_scores:
            # saved_scores[0] is the first seed
            PrecisionRecallDisplay.from_predictions(
                test_labels, saved_scores[0], name=readable_name, ax=axis)
    save_figure(figure, "precision_recall_curves.png")


def draw_cost_against_quality(summary: pandas.DataFrame) -> None:
    figure, axis = pyplot.subplots(figsize=(8, 5))
    for model_name, readable_name in MAIN_MODELS.items():
        if model_name in summary.index:
            result = summary.loc[model_name]
            axis.scatter(result["training_seconds"], result["precision_recall_auc"])
            axis.annotate(readable_name,
                          (result["training_seconds"], result["precision_recall_auc"]))
    axis.set(xscale="log", xlabel="Training time in seconds (log scale)",
             ylabel="Test PR-AUC")
    save_figure(figure, "cost_against_quality.png")


def create_report(prepared_data: PreparedData) -> None:
    """The stage "report". No number in the dissertation should be typed by hand."""
    summary = create_summary_table()
    summary.to_csv(settings.OUTPUT_FOLDER / "summary.csv")
    logger.info("Summary:\n%s", summary.round(3).to_string())

    test_labels = prepared_data.labels[prepared_data.periods.test_rows]
    draw_model_comparison(summary, share_without_skill=test_labels.mean())
    draw_precision_recall_curves(prepared_data)
    draw_cost_against_quality(summary)
