"""Turn a news headline into structured facts using the local LLM."""

import json
import re
import time
from typing import Literal

import ollama
from pydantic import BaseModel

from axion.tickers import resolve

MODEL = "qwen3:4b"


EventType = Literal[
    "monetary_policy",
    "earnings",
    "corporate_action",
    "commodities",
    "geopolitical",
    "macro_data",
    "other",
]
Tone = Literal["positive", "negative", "neutral", "mixed"]


class NewsFacts(BaseModel):
    event_type: EventType
    companies: list[str]  # names as written in the headline
    tone: Tone  # of the wording only
    is_fact: bool  # False if the headline is rumor or speculation
    evidence: str  # exact quote from the headline


SYSTEM_PROMPT = f"""You extract structured facts from one news headline.
Use only what the headline says. Do not predict prices or give advice.

- event_type: the category that fits the main event best.
  Use "corporate_action" only for mergers, acquisitions, buybacks, and stock
  splits, including rumored ones. Other news about a company is not a
  corporate action. Use "commodities" for news about the price or supply
  of oil, gas, metals, or crops, even if the cause is geopolitical.
  Use "other" for court cases, fines, regulation, and anything else that does
  not fit.
- companies: companies named in the headline, exactly as written. Do not
  convert them to ticker symbols. A description is not a name: for "the
  chipmaker raises prices", use []. Use [] if none.
- tone: the tone of the wording only, not the likely effect on any market or
  stock. Use "mixed" if the wording is clearly both positive and negative.
  If the tone is unclear or you are unsure, use "neutral".
- is_fact: true if reported as having happened, false if rumor or speculation.
- evidence: an exact quote copied from the headline that supports your answers.
  Do not change, add, or skip any words.

Reply only with JSON matching this schema:
{json.dumps(NewsFacts.model_json_schema())}"""


def mentions(headline: str, company: str) -> bool:
    """Check that the name appears as whole words, so "Meta" isn't in "Metal"."""
    # (?<!\w) and (?!\w) mean "no letter or digit just before/after". Unlike \b,
    # they also work for names that end in punctuation, such as "Yahoo!".
    pattern = rf"(?<!\w){re.escape(company)}(?!\w)"
    return bool(company.strip()) and re.search(pattern, headline) is not None


def extract(headline: str) -> NewsFacts:
    """Extract facts. Raises ValueError if the reply is invalid or not in the headline."""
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
    facts = NewsFacts.model_validate_json(response.message.content)
    # An empty string counts as a substring of anything, so reject blanks too.
    if not facts.evidence.strip() or facts.evidence not in headline:
        raise ValueError(f"Evidence is not a quote from the headline: {facts!r}")
    for company in facts.companies:
        if not mentions(headline, company):
            raise ValueError(f"Company is not in the headline: {company!r}")
    return facts


if __name__ == "__main__":
    samples = [
        "Federal Reserve cuts interest rates by 25 basis points",
        "Apple reports record quarterly revenue, beating estimates",
        "Microsoft rumored to be in talks to acquire a chip startup",
        "Amazon said to be weighing bid for struggling retailer, sources say",
        "Google wins court appeal while Meta faces record fine in EU privacy case",
        "Oil prices jump as Middle East tensions escalate",
    ]
    for sample in samples:
        print(sample)
        start = time.perf_counter()
        try:
            facts = extract(sample)
            print(f"  {facts}")
            print(f"  tickers: {[resolve(name) for name in facts.companies]}")
        except ValueError as error:
            print(f"  REJECTED: {error}")
        print(f"  {time.perf_counter() - start:.1f} seconds")
