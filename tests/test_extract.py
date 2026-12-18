"""Tests for axion.extract. Ollama is mocked, so no model is needed."""

from unittest.mock import Mock

import ollama
import pytest
from pydantic import ValidationError

from axion.extract import MODEL, NewsFacts, apply_ma_rule, extract, mentions

HEADLINE = "Apple beats estimates"
GOOD_REPLY = """{
    "is_ma_buyback_split": false,
    "event_type": "earnings",
    "second_event_type": "other",
    "companies": ["Apple"],
    "tone": "positive",
    "is_fact": true,
    "evidence": "beats estimates"
}"""


def mock_ollama(monkeypatch, reply: str) -> Mock:
    """Replace ollama.chat with a fake that always answers with `reply`."""
    message = ollama.Message(role="assistant", content=reply)
    fake_chat = Mock(return_value=ollama.ChatResponse(message=message))
    monkeypatch.setattr(ollama, "chat", fake_chat)
    return fake_chat


def test_returns_validated_facts(monkeypatch):
    mock_ollama(monkeypatch, GOOD_REPLY)

    assert extract(HEADLINE) == NewsFacts(
        is_ma_buyback_split=False,
        event_type="earnings",
        second_event_type="other",
        companies=["Apple"],
        tone="positive",
        is_fact=True,
        evidence="beats estimates",
    )


def test_calls_model_with_expected_settings(monkeypatch):
    fake_chat = mock_ollama(monkeypatch, GOOD_REPLY)

    extract(HEADLINE)

    sent = fake_chat.call_args.kwargs
    assert sent["model"] == MODEL
    assert sent["format"] == NewsFacts.model_json_schema()
    assert sent["think"] is False
    assert sent["options"] == {"temperature": 0}
    system, user = sent["messages"]
    assert "monetary_policy" in system["content"]  # the schema is in the prompt
    assert user["content"] == HEADLINE


@pytest.mark.parametrize(
    "bad_reply",
    [
        "Sorry, I can't help with that.",  # not JSON
        GOOD_REPLY.replace("earnings", "sports"),  # category not allowed
        '{"event_type": "earnings"}',  # missing fields
    ],
)
def test_rejects_bad_replies(monkeypatch, bad_reply):
    mock_ollama(monkeypatch, bad_reply)

    with pytest.raises(ValidationError):
        extract(HEADLINE)


@pytest.mark.parametrize(
    "bad_quote",
    [
        "beats all estimates",  # a word was added
        "Beats estimates",  # capitalization was changed
        "",  # no quote at all
        " ",  # blank quote
    ],
)
def test_rejects_evidence_not_in_headline(monkeypatch, bad_quote):
    mock_ollama(monkeypatch, GOOD_REPLY.replace("beats estimates", bad_quote))

    with pytest.raises(ValueError, match="not a quote"):
        extract(HEADLINE)


@pytest.mark.parametrize(
    "bad_company",
    [
        "Microsoft",  # not mentioned at all
        "Apple Inc.",  # not as written
        "AAPL",  # a ticker instead of the name
        "App",  # only part of a word
        "",  # blank name
    ],
)
def test_rejects_company_not_in_headline(monkeypatch, bad_company):
    reply = GOOD_REPLY.replace('["Apple"]', f'["Apple", "{bad_company}"]')
    mock_ollama(monkeypatch, reply)

    with pytest.raises(ValueError, match="Company is not in the headline"):
        extract(HEADLINE)


@pytest.mark.parametrize(
    "event_type", ["commodities", "product", "partnership", "legal_regulatory"]
)
def test_accepts_new_event_types(monkeypatch, event_type):
    mock_ollama(monkeypatch, GOOD_REPLY.replace("earnings", event_type))

    assert extract(HEADLINE).event_type == event_type


def test_corporate_action_is_kept_when_the_model_says_yes(monkeypatch):
    reply = GOOD_REPLY.replace("earnings", "corporate_action")
    reply = reply.replace('"is_ma_buyback_split": false', '"is_ma_buyback_split": true')
    mock_ollama(monkeypatch, reply)

    assert extract(HEADLINE).event_type == "corporate_action"


@pytest.mark.parametrize(
    ("headline", "company", "expected"),
    [
        ("Meta shares rise", "Meta", True),
        ("Metal prices rise", "Meta", False),
        ("Apple's profit falls", "Apple", True),
        ("Yahoo! names new boss", "Yahoo!", True),  # ends in punctuation
        ("AT&T cuts jobs", "AT&T", True),
        ("Amazon.com cuts jobs", "Amazon_com", False),
        ("AmazonXcom cuts jobs", "Amazon.com", False),  # "." is not a wildcard
    ],
)
def test_mentions_matches_whole_words(headline, company, expected):
    assert mentions(headline, company) is expected


def facts(is_ma: bool, first: str, second: str) -> NewsFacts:
    return NewsFacts(
        is_ma_buyback_split=is_ma,
        event_type=first,
        second_event_type=second,
        companies=[],
        tone="neutral",
        is_fact=True,
        evidence="x",
    )


@pytest.mark.parametrize(
    ("is_ma", "first", "second", "expected"),
    [
        (False, "corporate_action", "product", "product"),  # second choice
        (False, "corporate_action", "corporate_action", "other"),  # no second
        (True, "corporate_action", "product", "corporate_action"),  # real M&A
        (False, "earnings", "corporate_action", "earnings"),  # not affected
        (True, "partnership", "other", "partnership"),  # left as the model said
    ],
)
def test_corporate_action_needs_a_yes_to_the_ma_question(
    is_ma, first, second, expected
):
    assert apply_ma_rule(facts(is_ma, first, second)).event_type == expected


def test_extract_applies_the_ma_rule(monkeypatch):
    reply = GOOD_REPLY.replace(
        '"event_type": "earnings"', '"event_type": "corporate_action"'
    )
    reply = reply.replace(
        '"second_event_type": "other"', '"second_event_type": "partnership"'
    )
    mock_ollama(monkeypatch, reply)

    assert extract(HEADLINE).event_type == "partnership"


def test_prompt_defines_every_category_with_an_example():
    from typing import get_args

    from axion.extract import SYSTEM_PROMPT, EventType

    for category in get_args(EventType):
        assert f'"{category}"' in SYSTEM_PROMPT
    assert SYSTEM_PROMPT.count("Example:") == len(get_args(EventType))
