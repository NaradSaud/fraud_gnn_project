"""Start here: python main.py STAGE, for example python main.py ingest"""
import argparse
import logging
import sys
import time

from fraud_detection.common.errors import ProjectError
from fraud_detection.common.logging_setup import set_up_logging
from fraud_detection.common.run_manifest import write_manifest
from fraud_detection.stages import STAGES

logger = logging.getLogger("main")

# Numbers that the program gives back to the terminal. 0 always means success.
EXIT_SUCCESS = 0
EXIT_ERROR = 1
EXIT_STOPPED_BY_USER = 130


def read_chosen_stage() -> str:
    """Read the word after "python main.py". argparse also creates a help text."""
    parser = argparse.ArgumentParser(description="Fraud detection with graphs")
    parser.add_argument("stage", choices=[*STAGES, "all"])
    return parser.parse_args().stage


def run_stage(stage_name: str) -> None:
    stage = STAGES[stage_name]
    logger.info("===== Stage %s started =====", stage_name)
    start_time = time.perf_counter()

    if stage.needs_prepared_data:
        # imported here, because the first stages work without this file
        from fraud_detection.preparation.prepared_data import load_prepared_data
        stage.run(load_prepared_data())
    else:
        stage.run()

    minutes = (time.perf_counter() - start_time) / 60
    logger.info("===== Stage %s finished in %.1f minutes =====", stage_name, minutes)


def main() -> int:
    chosen_stage = read_chosen_stage()
    log_file = set_up_logging()
    logger.info("Log file: %s", log_file)

    if chosen_stage == "all":
        stage_names = [name for name, stage in STAGES.items() if stage.is_part_of_all]
    else:
        stage_names = [chosen_stage]

    try:
        write_manifest(stage_names, log_file)
        for stage_name in stage_names:
            run_stage(stage_name)
    except KeyboardInterrupt:
        # you pressed Ctrl+C
        logger.warning("Stopped by the user. Finished runs are saved.")
        return EXIT_STOPPED_BY_USER
    except ProjectError as error:
        # a problem that we expected: the message already explains what to do
        logger.error("%s: %s", type(error).__name__, error)
        logger.debug("Details", exc_info=True)
        return EXIT_ERROR
    except Exception:
        # a problem that we did not expect: write the file and line of the bug
        logger.exception("Unexpected error. This is probably a bug.")
        return EXIT_ERROR

    logger.info("Everything finished without errors")
    return EXIT_SUCCESS


# This line is true only when you start this file yourself, not when it is imported.
if __name__ == "__main__":
    sys.exit(main())
