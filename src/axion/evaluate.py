"""Score the extractor against hand-labeled headlines in evals/headlines.csv."""

import argparse
import csv
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from axion.extract import EventType, Tone, extract, mentions

LABELS_PATH = Path(__file__).parents[2] / "evals" / "headlines.csv"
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


def evaluate(labels: list[Label], show_mistakes: bool) -> dict[str, int]:
    """Return how many headlines were right for each field, and for all fields."""
    correct = dict.fromkeys([*FIELDS, "all fields"], 0)
    for label in labels:
        mistakes = find_mistakes(label)
        for field in FIELDS:
            correct[field] += field not in mistakes
        correct["all fields"] += not mistakes
        if mistakes and show_mistakes:
            print(label.headline)
            for field, problem in mistakes.items():
                print(f"  {field}: {problem}")
    return correct


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split

    labels = [label for label in load_labels(LABELS_PATH) if label.split == split]
    if not labels:
        print(f"No {split} headlines in {LABELS_PATH}")
        return
    print(f"Scoring {len(labels)} {split} headlines...")
    # Test mistakes stay hidden: reading them would tempt us to tune on them.
    correct = evaluate(labels, show_mistakes=split == "dev")
    print(f"\nResults on {split}:")
    for field, count in correct.items():
        print(f"  {field:<11} {count}/{len(labels)} ({count / len(labels):.0%})")


if __name__ == "__main__":
    main()
