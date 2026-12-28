"""Write down how a result was made, so somebody can repeat it."""
import importlib.metadata
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

from fraud_detection.common import settings
from fraud_detection.common.files import write_json

IMPORTANT_PACKAGES = ["numpy", "pandas", "scikit-learn", "torch", "xgboost", "pymongo"]


def get_git_commit() -> str:
    """The ID of the current code version. Works only inside a git folder."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=settings.PROJECT_FOLDER,
            capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"             # git is not installed, or there is no commit


def list_settings() -> dict:
    """All settings in CAPITAL letters, without the address that has the password."""
    return {
        name: str(value) for name, value in vars(settings).items()
        if name.isupper() and name != "MONGODB_URL"}


def write_manifest(stage_names: list[str], log_file: Path) -> None:
    manifest = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "stages": stage_names,
        "git_commit": get_git_commit(),
        "python_version": platform.python_version(),
        "computer": platform.platform(),
        "processor_cores": os.cpu_count(),
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in IMPORTANT_PACKAGES},
        "settings": list_settings(),
    }
    # same name as the log file, so both can be found together
    write_json(settings.OUTPUT_FOLDER / "manifests" / f"{log_file.stem}.json", manifest)
