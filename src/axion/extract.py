"""Turn a news headline into structured facts using the local LLM."""

import json
import time
from typing import Literal

import ollama
from pydantic import BaseModel

MODEL = "qwen3:4b"


class NewsFacts(BaseModel):
    event_type: Literal[
        "monetary_policy", "earnings", "geopolitical", "macro_data", "other"
    ]
    tickers: list[str]
    sentiment: Literal["positive", "negative", "neutral"]
    is_fact: bool  # False if the headline is rumor or speculation


SYSTEM_PROMPT = f"""You extract structured facts from one news headline.
Use only what the headline says. Do not predict prices or give advice.

- event_type: the category that fits best.
- tickers: stock ticker symbols of companies named in the headline. Use [] if none.
- sentiment: the tone of the news itself.
- is_fact: true if reported as having happened, false if rumor or speculation.

Reply only with JSON matching this schema:
{json.dumps(NewsFacts.model_json_schema())}"""


def extract(headline: str) -> NewsFacts:
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": headline},
        ],
        format=NewsFacts.model_json_schema(),
        think=False,
        options={"temperature": 0},
    )
    return NewsFacts.model_validate_json(response.message.content)


if __name__ == "__main__":
    samples = [
        "Federal Reserve cuts interest rates by 25 basis points",
        "Apple reports record quarterly revenue, beating estimates",
        "Microsoft rumored to be in talks to acquire a chip startup",
    ]
    for sample in samples:
        start = time.perf_counter()
        facts = extract(sample)
        seconds = time.perf_counter() - start
        print(sample)
        print(f"  {facts}")
        print(f"  {seconds:.1f} seconds")
