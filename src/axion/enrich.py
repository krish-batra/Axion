"""Run the extractor on stored headlines and save the results in news_facts.

Run: uv run python -m axion.enrich --limit 20
"""

import argparse
import datetime as dt
import statistics
import subprocess
import time

from axion import store
from axion.evaluate import model_digest
from axion.extract import extract
from axion.settings import REPO

EXTRACT_FILE = "src/axion/extract.py"


def prompt_commit(repo=REPO) -> str:
    """Return the last commit that changed extract.py, where the prompt lives.

    Commits to other files don't change it, so they don't cause re-extraction.
    """

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    if git("status", "--porcelain", "--", EXTRACT_FILE):
        raise SystemExit(
            f"{EXTRACT_FILE} has uncommitted changes. Commit it first, so every "
            "result can be traced to the prompt that produced it."
        )
    commit = git("log", "-1", "--format=%H", "--", EXTRACT_FILE)
    if not commit:
        raise SystemExit(f"{EXTRACT_FILE} has never been committed.")
    return commit


def enrich(con, limit: int, digest: str, commit: str) -> list[dict]:
    """Extract facts for up to `limit` headlines that have no result yet for
    this model and prompt. Return one summary per headline processed."""
    start = dt.datetime.now(dt.UTC)
    # Both reads go through the as_of functions, like all reads of the store.
    done = {row["news_id"] for row in store.facts_as_of(con, start, digest, commit)}
    todo = [row for row in store.news_as_of(con, start) if row["id"] not in done]

    results = []
    for row in todo[:limit]:
        began = time.perf_counter()
        try:
            facts, error = extract(row["headline"]), None
        except ValueError as rejection:
            # A reply that failed our checks. Ollama being down or similar is
            # not a ValueError, so it stops the run instead of being saved.
            facts, error = None, str(rejection)
        seconds = time.perf_counter() - began
        store.insert_facts(
            con, row["id"], facts, digest, commit, dt.datetime.now(dt.UTC), error=error
        )
        status = "ok" if facts else "rejected"
        print(f"  {status:<8} {seconds:4.1f}s  {row['headline']}")
        results.append({"news_id": row["id"], "status": status, "seconds": seconds})
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract facts from stored news.")
    parser.add_argument("--limit", type=int, default=20, help="headlines to process")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    digest, commit = model_digest(), prompt_commit()
    con = store.connect()
    try:
        results = enrich(con, args.limit, digest, commit)
    finally:
        con.close()

    if not results:
        print("Nothing to do: every headline has a result for this model and prompt.")
        return
    rejected = sum(result["status"] == "rejected" for result in results)
    median = statistics.median(result["seconds"] for result in results)
    print(
        f"Processed {len(results)} headlines: {len(results) - rejected} ok, "
        f"{rejected} rejected. Median {median:.1f} seconds per headline."
    )


if __name__ == "__main__":
    main()
