"""Score the extractor against hand-labeled headlines in evals/headlines.csv."""

import argparse
import csv
import json
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import ollama
from pydantic import BaseModel, ValidationError

from axion.extract import MODEL, EventType, Tone, extract, mentions

REPO = Path(__file__).parents[2]
LABELS_PATH = REPO / "evals" / "headlines.csv"
RESULTS_DIR = REPO / "evals" / "runs"
FIELDS = ["event_type", "companies", "tone", "is_fact"]


class Label(BaseModel):
    split: Literal["dev", "test"]
    headline: str
    event_type: EventType
    companies: set[str]  # a set, because order doesn't matter
    tone: Tone
    is_fact: bool


def load_labels(path: Path) -> list[Label]:
    """Read the CSV. Raises ValueError, naming the headline, if a row is wrong."""
    labels = []
    seen = set()
    # utf-8-sig also handles the invisible marker Excel puts at the file start.
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            headline = (row["headline"] or "").strip()
            if not headline:
                continue
            names = (row["companies"] or "").split(";")
            companies = {name.strip() for name in names if name.strip()}
            try:
                label = Label.model_validate(
                    {**row, "headline": headline, "companies": companies}
                )
            except ValidationError as error:
                raise ValueError(f"Bad label for {headline!r}: {error}") from error
            for company in companies:
                if not mentions(headline, company):
                    raise ValueError(f"{company!r} is not in {headline!r}")
            # A headline in both splits would make the test score meaningless.
            if headline.lower() in seen:
                raise ValueError(f"Duplicate headline: {headline!r}")
            seen.add(headline.lower())
            labels.append(label)
    return labels


def find_mistakes(label: Label) -> dict[str, str]:
    """Run the extractor on one headline and describe each field it got wrong."""
    try:
        facts = extract(label.headline)
    except ValueError as error:
        # A rejected reply gives us nothing usable, so every field is wrong.
        return {field: f"rejected ({error})" for field in FIELDS}
    mistakes = {}
    for field in FIELDS:
        expected = getattr(label, field)
        actual = getattr(facts, field)
        if field == "companies":
            actual = set(actual)
        if actual != expected:
            mistakes[field] = f"expected {expected}, got {actual}"
    return mistakes


def evaluate(
    labels: list[Label], show_mistakes: bool
) -> tuple[dict[str, int], list[float]]:
    """Return the number right for each field, and the seconds each headline took."""
    correct = dict.fromkeys([*FIELDS, "all fields"], 0)
    seconds = []
    for label in labels:
        start = time.perf_counter()
        mistakes = find_mistakes(label)
        seconds.append(round(time.perf_counter() - start, 2))
        for field in FIELDS:
            correct[field] += field not in mistakes
        correct["all fields"] += not mistakes
        if mistakes and show_mistakes:
            print(label.headline)
            for field, problem in mistakes.items():
                print(f"  {field}: {problem}")
    return correct, seconds


def run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def has_uncommitted_changes() -> bool:
    """Check for uncommitted edits, ignoring saved runs, which don't affect scores."""
    return run_git("status", "--porcelain", "--", ".", ":(exclude)evals/runs") != ""


def model_digest() -> str:
    """Return the ID of the exact model version Ollama has downloaded."""
    for model in ollama.list().models:
        if model.model == MODEL:
            return model.digest
    raise ValueError(f"{MODEL} is not downloaded. Run: ollama pull {MODEL}")


def describe_run(split: str) -> dict:
    """Record what is about to be tested: when, which code, and which model."""
    return {
        "timestamp": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "git_commit": run_git("rev-parse", "HEAD"),
        # True means files had unsaved-to-git edits, so the commit alone
        # doesn't identify the exact prompt or labels that were used.
        "uncommitted_changes": has_uncommitted_changes(),
        "model": MODEL,
        # The name can point to a newer download later; the digest can't.
        "model_digest": model_digest(),
        "split": split,
    }


def save_run(run: dict) -> Path:
    """Write one run to its own JSON file, named after its timestamp."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{run['timestamp']}.json"
    path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split

    labels = [label for label in load_labels(LABELS_PATH) if label.split == split]
    if not labels:
        print(f"No {split} headlines in {LABELS_PATH}")
        return
    run = describe_run(split)
    print(f"Scoring {len(labels)} {split} headlines...")
    # Test mistakes stay hidden: reading them would tempt us to tune on them.
    correct, seconds = evaluate(labels, show_mistakes=split == "dev")
    print(f"\nResults on {split}:")
    for field, count in correct.items():
        print(f"  {field:<11} {count}/{len(labels)} ({count / len(labels):.0%})")
    # The median is the middle value, so one slow model load doesn't distort it.
    median_seconds = round(statistics.median(seconds), 2)
    print(f"  median time {median_seconds} seconds per headline")

    run["headlines"] = len(labels)
    run["scores"] = {
        field: round(count / len(labels), 3) for field, count in correct.items()
    }
    run["median_seconds"] = median_seconds
    run["seconds_per_headline"] = seconds
    print(f"Saved to {save_run(run)}")


if __name__ == "__main__":
    main()
