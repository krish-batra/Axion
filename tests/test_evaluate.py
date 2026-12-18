"""Tests for axion.evaluate. The extractor is faked, so no model is needed."""

import json
import subprocess

import ollama
import pytest

from axion import evaluate
from axion.extract import MODEL, NewsFacts

HEADER = "split,headline,event_type,companies,tone,is_fact\n"
APPLE = "dev,Apple beats estimates,earnings,Apple,positive,TRUE\n"
MERGER = "test,Intel and AMD to merge,corporate_action,AMD; Intel,neutral,false\n"


def fake_model_list(*names: str) -> ollama.ListResponse:
    models = [{"model": name, "digest": f"digest-of-{name}"} for name in names]
    return ollama.ListResponse(models=models)


@pytest.fixture
def labels_file(tmp_path, monkeypatch):
    """Return a function that writes rows to a temporary labels file."""
    path = tmp_path / "headlines.csv"
    monkeypatch.setattr(evaluate, "LABELS_PATH", path)
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path / "runs")
    monkeypatch.setattr(ollama, "list", lambda: fake_model_list("other:1b", MODEL))
    monkeypatch.setattr(
        evaluate, "run_git", lambda *args: "abc123" if args[0] == "rev-parse" else ""
    )

    def write(rows: str):
        path.write_text(HEADER + rows, encoding="utf-8-sig")
        return path

    return write


def fake_extract(headline: str) -> NewsFacts:
    """Get everything right for Apple, and only the tone wrong for the merger."""
    if headline.startswith("Apple"):
        return NewsFacts(
            is_ma_buyback_split=False,
            event_type="earnings",
            second_event_type="other",
            companies=["Apple"],
            tone="positive",
            is_fact=True,
            evidence=headline,
        )
    return NewsFacts(
        is_ma_buyback_split=True,
        event_type="corporate_action",
        second_event_type="other",
        companies=["Intel", "AMD"],
        tone="positive",
        is_fact=False,
        evidence=headline,
    )


def test_loads_labels_and_skips_blank_rows(labels_file):
    labels = evaluate.load_labels(labels_file(APPLE + ",,,,,\n" + MERGER))

    assert [label.split for label in labels] == ["dev", "test"]
    assert labels[0].is_fact is True
    assert labels[1].companies == {"Intel", "AMD"}


@pytest.mark.parametrize(
    "bad_rows",
    [
        APPLE.replace("earnings", "earning"),  # typo in a category
        APPLE.replace("dev", ""),  # no split
        APPLE.replace("TRUE", ""),  # unfinished row
        APPLE.replace(",Apple,", ",Microsoft,"),  # company not in headline
        APPLE + APPLE.replace("dev", "test"),  # same headline in both splits
    ],
)
def test_rejects_bad_labels(labels_file, bad_rows):
    with pytest.raises(ValueError):
        evaluate.load_labels(labels_file(bad_rows))


def test_counts_correct_fields(labels_file, monkeypatch):
    monkeypatch.setattr(evaluate, "extract", fake_extract)
    labels = evaluate.load_labels(labels_file(APPLE + MERGER))

    correct, seconds = evaluate.evaluate(labels, show_mistakes=False)

    assert len(seconds) == 2
    assert correct == {
        "event_type": 2,
        "companies": 2,  # right even though the order differs
        "tone": 1,
        "is_fact": 2,
        "all fields": 1,
    }


def test_rejected_reply_counts_as_all_wrong(labels_file, monkeypatch):
    def reject(headline):
        raise ValueError("bad quote")

    monkeypatch.setattr(evaluate, "extract", reject)
    labels = evaluate.load_labels(labels_file(APPLE))

    correct, _ = evaluate.evaluate(labels, show_mistakes=False)
    assert set(correct.values()) == {0}


def test_defaults_to_dev(labels_file, monkeypatch, capsys):
    labels_file(APPLE + MERGER)
    monkeypatch.setattr(evaluate, "extract", fake_extract)
    monkeypatch.setattr("sys.argv", ["evaluate"])

    evaluate.main()

    output = capsys.readouterr().out
    assert "Results on dev" in output
    assert "1/1" in output
    assert "Results on test" not in output


def test_test_split_hides_mistakes(labels_file, monkeypatch, capsys):
    labels_file(APPLE + MERGER)
    monkeypatch.setattr(evaluate, "extract", fake_extract)
    monkeypatch.setattr("sys.argv", ["evaluate", "--split", "test"])

    evaluate.main()

    output = capsys.readouterr().out
    assert "Results on test" in output
    assert "0/1" in output  # the tone was wrong
    assert "Intel and AMD" not in output


def test_saves_run(labels_file, monkeypatch, tmp_path):
    labels_file(APPLE + MERGER)
    monkeypatch.setattr(evaluate, "extract", fake_extract)
    monkeypatch.setattr("sys.argv", ["evaluate", "--split", "test"])

    evaluate.main()

    [path] = (tmp_path / "runs").glob("*.json")
    run = json.loads(path.read_text(encoding="utf-8"))
    assert run["timestamp"] == path.stem
    assert run["git_commit"] == "abc123"
    assert run["uncommitted_changes"] is False
    assert run["model"] == MODEL
    assert run["model_digest"] == f"digest-of-{MODEL}"
    assert run["split"] == "test"
    assert run["headlines"] == 1
    assert run["scores"] == {
        "event_type": 1.0,
        "companies": 1.0,
        "tone": 0.0,
        "is_fact": 1.0,
        "all fields": 0.0,
    }
    assert len(run["seconds_per_headline"]) == 1


def test_no_headlines_saves_nothing(labels_file, monkeypatch, tmp_path):
    labels_file(APPLE)
    monkeypatch.setattr("sys.argv", ["evaluate", "--split", "test"])

    evaluate.main()

    assert not (tmp_path / "runs").exists()


def test_run_git_reads_this_repo():
    assert len(evaluate.run_git("rev-parse", "HEAD")) == 40


def test_missing_model_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(ollama, "list", lambda: fake_model_list("other:1b"))

    with pytest.raises(ValueError, match="ollama pull"):
        evaluate.model_digest()


def test_saved_runs_do_not_count_as_uncommitted_changes(monkeypatch, tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    monkeypatch.setattr(evaluate, "REPO", tmp_path)
    runs = tmp_path / "evals" / "runs"
    runs.mkdir(parents=True)

    (runs / "1.json").write_text("{}")
    assert evaluate.has_uncommitted_changes() is False

    (tmp_path / "evals" / "headlines.csv").write_text("new label")
    assert evaluate.has_uncommitted_changes() is True
