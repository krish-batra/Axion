"""Tests for axion.tickers."""

import pytest

from axion.tickers import TICKERS, resolve


@pytest.mark.parametrize(
    ("name", "ticker"),
    [
        ("Microsoft", "MSFT"),
        ("Apple", "AAPL"),
        ("Google", "GOOGL"),
        ("Alphabet", "GOOGL"),  # two names, same company
        ("NVIDIA", "NVDA"),  # capitalization is ignored
        (" Tesla ", "TSLA"),  # so are surrounding spaces
    ],
)
def test_resolves_known_names(name, ticker):
    assert resolve(name) == ticker


@pytest.mark.parametrize("name", ["Acme Corp", "Appl", "Apple Hospitality", ""])
def test_unknown_names_stay_unresolved(name):
    assert resolve(name) is None


def test_table_keys_are_lowercase():
    # resolve() lowercases its input, so any other key could never match.
    assert all(key == key.lower() for key in TICKERS)
