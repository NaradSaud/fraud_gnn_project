"""The only file that knows how to connect to MongoDB."""
import functools
import logging

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import AutoReconnect, OperationFailure, PyMongoError

from fraud_detection.common import settings
from fraud_detection.common.errors import ConfigurationError
from fraud_detection.common.logging_setup import hide_password
from fraud_detection.common.retry import retry

logger = logging.getLogger(__name__)

# Problems of the network or of a starting server. They often disappear by themselves.
TEMPORARY_ERRORS = (AutoReconnect,)

# Names of the collections. A collection in MongoDB is like a table.
TRANSACTIONS = "transactions"                  # raw rows of train_transaction.csv
IDENTITIES = "identities"                      # raw rows of train_identity.csv
REJECTED_ROWS = "rejected_rows"                # bad rows with the reason
INGESTION_RUNS = "ingestion_runs"              # history: which file, when, how many
COLUMN_LISTS = "column_lists"                  # the columns of each collection


@retry(TEMPORARY_ERRORS, number_of_attempts=3)
def open_connection() -> MongoClient:
    client = MongoClient(settings.MONGODB_URL, serverSelectionTimeoutMS=5_000)
    # MongoClient connects later, in the background. "ping" forces a real connection
    # now, so a wrong address fails here and not in the middle of the work.
    client.admin.command("ping")
    return client


@functools.lru_cache(maxsize=1)
def get_database() -> Database:
    """Return the database. lru_cache keeps the result, so we connect only once."""
    address = hide_password(settings.MONGODB_URL)
    try:
        client = open_connection()
    except OperationFailure as error:
        raise ConfigurationError(
            f"MongoDB refused the login for {address}. Check user and password "
            "in the .env file.") from error
    except PyMongoError as error:
        raise ConfigurationError(
            f"MongoDB does not answer at {address}. Is it running? "
            "Try: docker compose up -d mongodb") from error

    logger.info("Connected to %s, database %s", address, settings.MONGODB_DATABASE)
    return client[settings.MONGODB_DATABASE]
