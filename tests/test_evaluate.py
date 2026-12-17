"""Tests for axion.evaluate. The extractor is faked, so no model is needed."""

import pytest

from axion import evaluate
from axion.extract import NewsFacts

HEADER = "split,headline,event_type,companies,tone,is_fact\n"
APPLE = "dev,Apple beats estimates,earnings,Apple,positive,TRUE\n"
MERGER = "test,Intel and AMD to merge,corporate_action,AMD; Intel,neutral,false\n"


@pytest.fixture
def labels_file(tmp_path, monkeypatch):
    """Return a function that writes rows to a temporary labels file."""
    path = tmp_path / "headlines.csv"
    monkeypatch.setattr(evaluate, "LABELS_PATH", path)

    def write(rows: str):
        path.write_text(HEADER + rows, encoding="utf-8-sig")
        return path

    return write


def fake_extract(headline: str) -> NewsFacts:
    """Get everything right for Apple, and only the tone wrong for the merger."""
    if headline.startswith("Apple"):
        return NewsFacts(
            event_type="earnings",
            companies=["Apple"],
            tone="positive",
            is_fact=True,
            evidence=headline,
        )
    return NewsFacts(
        event_type="corporate_action",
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

    assert evaluate.evaluate(labels, show_mistakes=False) == {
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

    assert set(evaluate.evaluate(labels, show_mistakes=False).values()) == {0}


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
