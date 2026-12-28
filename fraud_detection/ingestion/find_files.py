"""Find the CSV files on Kaggle or on your own computer."""
from pathlib import Path

from fraud_detection.common import settings
from fraud_detection.common.errors import ConfigurationError


def find_file(file_name: str) -> Path:
    for folder in [settings.KAGGLE_INPUT_FOLDER, settings.LOCAL_DATA_FOLDER]:
        # rglob also searches in all subfolders
        matching_files = sorted(folder.rglob(file_name))
        if matching_files:
            return matching_files[0]
    raise ConfigurationError(
        f"{file_name} was not found. Copy it into {settings.LOCAL_DATA_FOLDER}, or add "
        "the IEEE-CIS competition data to your Kaggle notebook.")
