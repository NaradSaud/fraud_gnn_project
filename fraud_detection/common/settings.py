"""Every choice of the project in one place.

Values that differ between computers (passwords, addresses) come from the .env file.
Values that belong to the research (split, seeds) are written here.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# settings.py is in fraud_detection/common, so the project folder is 3 levels up
PROJECT_FOLDER = Path(__file__).resolve().parents[2]

# Read the .env file. Real environment variables win if both exist.
load_dotenv(PROJECT_FOLDER / ".env")

# ---------------------------------------------------------------- quick trial
# With QUICK_ROWS=50000 the whole program runs in minutes instead of hours.
QUICK_ROWS = int(os.environ.get("QUICK_ROWS", "0"))

# ---------------------------------------------------------------- data source
DATA_SOURCE = os.environ.get("DATA_SOURCE", "mongodb")         # "mongodb" or "csv"
KAGGLE_INPUT_FOLDER = Path("/kaggle/input")
LOCAL_DATA_FOLDER = PROJECT_FOLDER / "data"

# ---------------------------------------------------------------- MongoDB
MONGODB_URL = os.environ.get("MONGODB_URL", "mongodb://localhost:27017")
MONGODB_DATABASE = os.environ.get("MONGODB_DATABASE", "fraud_detection")
if QUICK_ROWS:
    # quick trials use their own database, so they can't damage the real data
    MONGODB_DATABASE += "_quick"

ROWS_PER_DATABASE_BATCH = 5_000      # how many rows travel to MongoDB together
MAXIMUM_REJECTED_SHARE = 0.01        # stop if more than 1% of the rows are bad

# ---------------------------------------------------------------- results
# quick trials also use their own folder, so results never mix
OUTPUT_FOLDER = PROJECT_FOLDER / ("outputs_quick" if QUICK_ROWS else "outputs")

# ---------------------------------------------------------------- time split
TRAINING_SHARE = 0.70
VALIDATION_SHARE = 0.10              # the remaining 20% is the test period

# ---------------------------------------------------------------- features
MAXIMUM_EMPTY_SHARE = 0.90           # drop columns with more empty cells than this
FILL_VALUE_FOR_RANDOM_FOREST = -999
LARGEST_SCALED_VALUE = 10            # limit extreme values for the neural models

# ---------------------------------------------------------------- graph
# Two transactions are linked when they share ALL columns of a key.
LINK_KEYS = {
    "card_identity": ["card1", "card2", "card3", "card5", "addr1"],
    "card_and_email": ["card1", "P_emaildomain"],
}
NEIGHBOURS_PER_KEY = 5               # link to the 5 most recent earlier ones

# ---------------------------------------------------------------- neural models
BATCH_SIZE = 2048                    # transactions per learning step
MAXIMUM_EPOCHS = 60                  # one epoch = every training row seen once
PATIENCE_IN_EPOCHS = 8               # stop after this many epochs without improvement
DROPOUT_RATE = 0.3                   # share of units that are switched off in training
WEIGHT_DECAY = 1e-5                  # keeps the weights small

# ---------------------------------------------------------------- repeated runs
RANDOM_SEEDS = [42, 43, 44]          # each model is trained once with each seed
