# Axion

Axion is a local-first, personal investment research and paper-trading system.
It runs on one person's machine and never trades real money.

## Hard rules

Never break these. If a request seems to need it, stop and ask first.

1. **Paper trading only.** Do not write code that places, routes, or prepares
   real-money orders, including behind a flag or "for later". All trading is
   simulated.
2. **The LLM only extracts facts.** The local model (Ollama, `qwen3:4b`) turns
   text into structured facts, each with a citation to its source text. It never
   forecasts prices, sizes positions, or places orders. Those jobs belong to
   deterministic Python and statistical models.
3. **No look-ahead.** Every data read takes an `as_of` timestamp and returns only
   what was known at that moment. Filter on when the data became *available*, not
   the period it describes: Q1 earnings published on 30 April are invisible to a
   read with an `as_of` of 15 April.
   - Compare `as_of` against the publication timestamp. Ingestion time is for
     auditing.
   - If a source's publication timestamp is missing or untrustworthy, use the
     later of publication and ingestion time. For backfilled data, add a
     conservative availability lag (e.g. economic releases available from the
     official release time, filings from the SEC acceptance time).
   - Store a revised figure as a new record with its own publication timestamp.
     Never overwrite the original.
   - All reads of stored data go through the as_of functions in store.py; no
     direct SQL outside store.py. Exception: tests/test_store.py may query
     tables directly to check what was stored.
   - Split- and dividend-adjusted prices are rewritten after every later split
     or dividend, so their levels contain future knowledge. Backtest strategies
     use them only as ratios (returns, or a price against its own average),
     never as price levels. Live trading uses raw prices.
4. **No secrets in code or commits.** API keys live in `.env` (ignored by git) and
   are loaded with `pydantic-settings`. Never hardcode, print, or log them.
5. **Timestamps and source on everything.** Every stored record keeps source,
   event timestamp, publication timestamp, and ingestion timestamp.
6. **Only the user resumes trading.** Claude never runs `axion.kill --resume`,
   and never deletes or edits `data/HALT`. Halting with `axion.kill` is always
   allowed.
7. **No tuning on the full period.** Any parameter tuning must use walk-forward
   testing; never pick parameters by looking at the full-period result.

## Environment

- Windows 11 and PowerShell. Give commands in PowerShell syntax, not bash.
- Python 3.13, managed by uv. Always use `uv run` and `uv add`, never `pip`.

| Task                      | Command                  |
| ------------------------- | ------------------------ |
| Install dependencies      | `uv sync`                |
| Add a dependency          | `uv add <package>`       |
| Add a dev-only dependency | `uv add --dev <package>` |
| Run the app               | `uv run axion`           |
| Run the tests             | `uv run pytest`          |
| Check code style          | `uv run ruff check .`    |
| Format code               | `uv run ruff format .`   |

## Layout

- `src/axion/`: the package
- `tests/`: the tests
- `data/`: local data files, ignored by git

## Code and tests

- Keep code simple. Prefer plain functions and clear names over clever
  abstractions, and don't build for needs that don't exist yet.
- Every module gets pytest tests: `src/axion/prices.py` is tested in
  `tests/test_prices.py`.
- Any function that reads data needs a test proving it does not return data from
  after `as_of`.
- Tests must not need the internet, real API keys, or a running Ollama. Use small
  fake data instead.

## Working with me

I'm learning, so explain as you go:

- Say what each command does, in plain language, before running it or asking me
  to run it.
- Say what each new or changed file is for and how it fits with the rest.
- Define finance, statistics, and programming terms the first time they come up.

Also:

- Challenge my assumptions and say when something is unnecessary or
  over-engineered.
- Before recommending a library or API, check its current official docs.
