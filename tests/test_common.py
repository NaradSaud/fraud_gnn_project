import pytest

from fraud_detection.common.files import read_json, write_json
from fraud_detection.common.logging_setup import hide_password
from fraud_detection.common.retry import retry


def test_password_is_hidden_in_logs():
    address = "mongodb://user:secret@localhost:27017"
    assert hide_password(address) == "mongodb://user:***@localhost:27017"


def test_retry_repeats_temporary_errors():
    attempts = []

    @retry((ConnectionError,), number_of_attempts=3, first_wait_seconds=0)
    def works_at_the_third_attempt():
        attempts.append("attempt")
        if len(attempts) < 3:
            raise ConnectionError("not yet")
        return "done"

    assert works_at_the_third_attempt() == "done"
    assert len(attempts) == 3


def test_retry_does_not_repeat_other_errors():
    attempts = []

    @retry((ConnectionError,), first_wait_seconds=0)
    def has_a_real_bug():
        attempts.append("attempt")
        raise ValueError("a bug stays a bug")

    with pytest.raises(ValueError):
        has_a_real_bug()
    assert len(attempts) == 1


def test_json_file_round_trip(tmp_path):
    # tmp_path is an empty folder that pytest creates for this test
    file_path = tmp_path / "folder" / "result.json"
    write_json(file_path, {"score": 0.5})
    assert read_json(file_path) == {"score": 0.5}
