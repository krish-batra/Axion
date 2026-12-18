"""Tests for the kill switch, axion.kill."""

import datetime as dt
import json

import pytest

from axion import kill, risk, store


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("AXION_DB_PATH", str(tmp_path / "test.duckdb"))


def events():
    con = store.connect()
    try:
        return store.risk_events_as_of(con, dt.datetime.now(dt.UTC))
    finally:
        con.close()


def test_kill_writes_flag_and_logs_it(halt_path):
    kill.main(["--reason", "testing"])

    assert risk.is_halted()
    assert json.loads(halt_path.read_text())["reason"] == "testing"
    [event] = events()
    assert (event["kind"], event["reason"]) == ("halt", "testing")


def test_resume_refuses_without_a_person_at_the_keyboard(halt_path, monkeypatch):
    kill.main([])
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    with pytest.raises(SystemExit, match="must be run by a person"):
        kill.main(["--resume"])
    assert risk.is_halted()


def test_resume_needs_the_word_resume(halt_path, monkeypatch):
    kill.main([])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")

    with pytest.raises(SystemExit, match="Not resumed"):
        kill.main(["--resume"])
    assert risk.is_halted()


def test_resume_by_a_person_clears_flag_and_logs_it(halt_path, monkeypatch):
    kill.main([])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "RESUME")

    kill.main(["--resume"])

    assert not risk.is_halted()
    assert [event["kind"] for event in events()] == ["halt", "resume"]


def test_resume_when_not_halted_does_nothing(capsys):
    kill.main(["--resume"])
    assert "Not halted" in capsys.readouterr().out
