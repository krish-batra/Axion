"""Tests for axion.enrich. The extractor is faked, so no model is needed."""

import datetime as dt
import subprocess

import pytest

from axion import enrich, store
from axion.extract import NewsFacts

UTC = dt.UTC
HEADLINES = ["Apple beats estimates", "Microsoft cuts jobs", "Nvidia shares rise"]


@pytest.fixture
def con(tmp_path):
    connection = store.connect(tmp_path / "test.duckdb")
    for number, headline in enumerate(HEADLINES):
        published = dt.datetime(2026, 12, 1, 10, number, tzinfo=UTC)
        store.insert_news(
            connection,
            store.NewsItem(
                source="fake",
                source_id=str(number),
                headline=headline,
                published_at=published,
                ingested_at=published,
                time_source="reported",
            ),
        )
    yield connection
    connection.close()


def fake_extract(headline: str) -> NewsFacts:
    return NewsFacts(
        is_ma_buyback_split=False,
        event_type="other",
        second_event_type="other",
        companies=[],
        tone="neutral",
        is_fact=True,
        evidence=headline,
    )


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(enrich, "extract", fake_extract)


def facts_now(con, **filters):
    return store.facts_as_of(con, dt.datetime.now(UTC), **filters)


def test_processes_at_most_limit_headlines(con, fake_model):
    results = enrich.enrich(con, 2, "digest", "commit-a")

    assert [result["status"] for result in results] == ["ok", "ok"]
    assert [row["headline"] for row in facts_now(con)] == HEADLINES[:2]


def test_rerun_skips_work_already_done(con, fake_model):
    enrich.enrich(con, 2, "digest", "commit-a")

    second = enrich.enrich(con, 10, "digest", "commit-a")
    assert [row["news_id"] for row in second] == [3]  # only the one left
    assert enrich.enrich(con, 10, "digest", "commit-a") == []
    assert len(facts_now(con)) == 3


def test_new_prompt_or_model_version_runs_again(con, fake_model):
    enrich.enrich(con, 10, "digest", "commit-a")

    assert len(enrich.enrich(con, 10, "digest", "commit-b")) == 3
    assert len(enrich.enrich(con, 10, "other-digest", "commit-a")) == 3
    assert len(facts_now(con, prompt_commit="commit-a", model_digest="digest")) == 3


def test_rejected_extraction_is_saved_and_not_retried(con, monkeypatch):
    def picky_extract(headline):
        if headline.startswith("Microsoft"):
            raise ValueError("Company is not in the headline: 'MSFT'")
        return fake_extract(headline)

    monkeypatch.setattr(enrich, "extract", picky_extract)

    results = enrich.enrich(con, 10, "digest", "commit-a")

    assert [result["status"] for result in results] == ["ok", "rejected", "ok"]
    rejected = [row for row in facts_now(con) if row["status"] == "rejected"]
    assert [row["headline"] for row in rejected] == ["Microsoft cuts jobs"]
    assert "not in the headline" in rejected[0]["error"]
    assert enrich.enrich(con, 10, "digest", "commit-a") == []


def test_model_outage_stops_the_run_without_saving(con, monkeypatch):
    def broken_extract(headline):
        raise ConnectionError("Ollama is not running")

    monkeypatch.setattr(enrich, "extract", broken_extract)

    with pytest.raises(ConnectionError):
        enrich.enrich(con, 10, "digest", "commit-a")
    assert facts_now(con) == []


def test_extraction_time_is_recorded(con, fake_model):
    before = dt.datetime.now(UTC)
    enrich.enrich(con, 1, "digest", "commit-a")
    after = dt.datetime.now(UTC)

    [row] = facts_now(con)
    assert before <= row["extracted_at"] <= after
    assert row["model_digest"] == "digest"
    assert row["prompt_commit"] == "commit-a"


# --- prompt_commit ---


def git(repo, *args):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    return subprocess.run(
        ["git", *identity, *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src" / "axion").mkdir(parents=True)
    (tmp_path / enrich.EXTRACT_FILE).write_text("PROMPT = 'v1'\n")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "-m", "prompt v1")
    return tmp_path


def test_prompt_commit_is_last_commit_to_extract_file(repo):
    prompt_version = git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_text("unrelated\n")
    git(repo, "add", ".")
    git(repo, "commit", "--quiet", "-m", "unrelated change")

    assert enrich.prompt_commit(repo) == prompt_version


def test_uncommitted_prompt_change_stops_the_run(repo):
    (repo / enrich.EXTRACT_FILE).write_text("PROMPT = 'v2'\n")

    with pytest.raises(SystemExit, match="uncommitted changes"):
        enrich.prompt_commit(repo)


# --- command line ---


def test_cli_reports_and_rerun_has_nothing_to_do(con, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(enrich, "extract", fake_extract)
    monkeypatch.setattr(enrich, "model_digest", lambda: "digest")
    monkeypatch.setattr(enrich, "prompt_commit", lambda: "commit-a")
    monkeypatch.setenv("AXION_DB_PATH", str(tmp_path / "test.duckdb"))
    con.close()  # the command opens the database itself

    enrich.main(["--limit", "5"])
    assert "Processed 3 headlines: 3 ok, 0 rejected." in capsys.readouterr().out

    enrich.main(["--limit", "5"])
    assert "Nothing to do" in capsys.readouterr().out


def test_cli_rejects_zero_limit():
    with pytest.raises(SystemExit):
        enrich.main(["--limit", "0"])
