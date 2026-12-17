"""Tests for axion.extract. Ollama is mocked, so no model is needed."""

from unittest.mock import Mock

import ollama
import pytest
from pydantic import ValidationError

from axion.extract import MODEL, NewsFacts, extract, mentions

HEADLINE = "Apple beats estimates"
GOOD_REPLY = """{
    "event_type": "earnings",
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
        event_type="earnings",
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


@pytest.mark.parametrize("event_type", ["corporate_action", "commodities"])
def test_accepts_new_event_types(monkeypatch, event_type):
    mock_ollama(monkeypatch, GOOD_REPLY.replace("earnings", event_type))

    assert extract(HEADLINE).event_type == event_type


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
