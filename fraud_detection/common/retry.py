"""Try a step again when the problem is probably temporary."""
import functools
import logging
import time

logger = logging.getLogger(__name__)


def retry(temporary_errors: tuple, number_of_attempts: int = 4,
          first_wait_seconds: float = 1.0):
    """Decorator: put @retry(...) above a function to repeat it after an error.

    The waiting time doubles after each failure: 1, 2, 4 seconds. This gives a busy
    server time to recover. Only the errors that you list are repeated. A wrong
    password, for example, will not become right by trying again.
    """
    def add_retry(function):
        @functools.wraps(function)             # keeps the name of the function
        def function_with_retry(*arguments, **named_arguments):
            for attempt in range(1, number_of_attempts + 1):
                try:
                    return function(*arguments, **named_arguments)
                except temporary_errors as error:
                    if attempt == number_of_attempts:
                        raise                  # give up, the caller must handle it
                    wait_seconds = first_wait_seconds * 2 ** (attempt - 1)
                    logger.warning(
                        "%s failed (attempt %d of %d): %s. Next try in %.0f seconds",
                        function.__name__, attempt, number_of_attempts, error,
                        wait_seconds)
                    time.sleep(wait_seconds)
        return function_with_retry
    return add_retry
