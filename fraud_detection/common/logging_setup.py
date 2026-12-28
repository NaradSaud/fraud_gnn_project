"""Write every message to the screen and to a log file."""
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

from fraud_detection.common import settings

# Example of a line:
# 2026-12-26 21:04:11 | INFO | fraud_detection.graph.graph_construction | Links: 4,409,196
MESSAGE_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def set_up_logging() -> Path:
    """Call this once, at the start of main.py. Returns the path of the log file."""
    log_folder = settings.OUTPUT_FOLDER / "logs"
    log_folder.mkdir(parents=True, exist_ok=True)

    # one file per start of the program, named after the time
    start_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = log_folder / f"run_{start_time}.log"

    logging.basicConfig(
        level=logging.INFO,                  # hide DEBUG messages, show the rest
        format=MESSAGE_FORMAT,
        datefmt=TIME_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),                   # the screen
            logging.FileHandler(log_file, encoding="utf-8"),     # the file
        ],
    )
    return log_file


def hide_password(address: str) -> str:
    """mongodb://user:secret@host becomes mongodb://user:***@host.

    Use this before you log an address. Log files are often shared.
    """
    return re.sub(r"(://[^:/@]+:)[^@]+(@)", r"\1***\2", address)
