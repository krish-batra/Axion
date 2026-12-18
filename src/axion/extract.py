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
    "product",
    "partnership",
    "legal_regulatory",
    "commodities",
    "geopolitical",
    "macro_data",
    "other",
]
Tone = Literal["positive", "negative", "neutral", "mixed"]


class NewsFacts(BaseModel):
    # Asked first, so the model answers the narrow yes/no question before
    # choosing a category. Python enforces it afterwards (see apply_ma_rule).
    is_ma_buyback_split: bool
    event_type: EventType
    second_event_type: EventType  # the next best category, used as a fallback
    companies: list[str]  # names as written in the headline
    tone: Tone  # of the wording only
    is_fact: bool  # False if the headline is rumor or speculation
    evidence: str  # exact quote from the headline


SYSTEM_PROMPT = f"""You extract structured facts from one news headline.
Use only what the headline says. Do not predict prices or give advice.

- is_ma_buyback_split: true only if the headline is about a merger, an
  acquisition, a share buyback, or a stock split, including rumored ones.
- event_type: the category that fits the main event best:
  - "monetary_policy": central bank decisions. Example: "Bank of Canada holds
    rates at 3%".
  - "earnings": company results and forecasts of them. Example: "Acme's
    quarterly profit doubles".
  - "corporate_action": mergers, acquisitions, buybacks, and stock splits only.
    Example: "Acme to buy rival Globex for $2 billion".
  - "product": product launches, updates, recalls, and outages. Example:
    "Acme's cloud service goes down for six hours".
  - "partnership": deals and collaborations between companies that are not a
    merger or acquisition. Example: "Acme and Initech team up on battery
    research".
  - "legal_regulatory": lawsuits, fines, investigations, regulators, laws, and
    export rules. Example: "Regulators fine Acme $50 million over data leak".
  - "commodities": the price or supply of oil, gas, metals, or crops, whatever
    the cause. Example: "Copper hits two-year high on mine strike".
  - "geopolitical": wars, sanctions, elections, and relations between
    countries. Example: "Brazil and Argentina sign trade pact".
  - "macro_data": economic statistics. Example: "German factory orders fall 3%
    in October".
  - "other": anything else, such as stock moves, strategy changes, or
    management changes. Example: "Acme shares jump 8% in heavy trading".
- second_event_type: the next best category from the same list.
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


def apply_ma_rule(facts: NewsFacts) -> NewsFacts:
    """A headline that isn't about M&A, a buyback or a split can't be a
    corporate action. Fall back to the model's second choice, or "other"."""
    if facts.event_type != "corporate_action" or facts.is_ma_buyback_split:
        return facts
    fallback = facts.second_event_type
    if fallback == "corporate_action":
        fallback = "other"
    return facts.model_copy(update={"event_type": fallback})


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
    return apply_ma_rule(facts)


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
