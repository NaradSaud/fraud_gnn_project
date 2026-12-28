"""Safe writing of small files."""
import json
from pathlib import Path


def write_json(file_path: Path, content) -> None:
    """Write a JSON file completely or not at all.

    The text goes to a temporary file first, which then gets the final name. If the
    program stops in the middle, there is never a half-written file.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = file_path.with_name(file_path.name + ".temporary")
    temporary_file.write_text(json.dumps(content, indent=2), encoding="utf-8")
    temporary_file.replace(file_path)


def read_json(file_path: Path):
    return json.loads(file_path.read_text(encoding="utf-8"))
