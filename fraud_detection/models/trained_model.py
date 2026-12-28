"""One common shape for every trained model."""
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy


@dataclass
class TrainedModel:
    """XGBoost and GraphSAGE look different inside, but both are returned like this.

    So the evaluation code works for every model, also for future ones.
    """
    model: Any                                             # the model object itself
    score_rows: Callable[[numpy.ndarray], numpy.ndarray]   # row numbers -> scores
    training_seconds: float
    details: dict = field(default_factory=dict)            # trees, epochs, settings
