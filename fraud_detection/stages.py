"""The list of stages. main.py runs them by name."""
from collections.abc import Callable
from dataclasses import dataclass

from fraud_detection.ingestion.load_csv_to_mongodb import ingest_training_data


@dataclass
class Stage:
    run: Callable                      # the function that does the work
    needs_prepared_data: bool = True   # does the function want the prepared data?
    is_part_of_all: bool = True        # does "python main.py all" include it?


STAGES = {
    "ingest": Stage(ingest_training_data, needs_prepared_data=False),
}
