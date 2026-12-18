# Labeling headlines

`headlines.csv` holds real headlines with the right answers, written by hand.
`src/axion/evaluate.py` compares the model's answers with them.

1. Collect 30-50 real headlines. Mix topics, and include rumors, headlines with
   two companies, and headlines with none.
2. Choose each headline's split before seeing what the model says about it. Put
   about two thirds in `dev` and the rest in `test`, with a similar mix in each.
3. Label from the headline alone, without running the model first. Otherwise its
   answers will influence yours.

Don't put headlines we already used while writing the prompt in `test`.

| Column         | What to write                                                         |
| -------------- | --------------------------------------------------------------------- |
| `split`        | `dev` or `test`                                                       |
| `headline`     | The headline, exactly as published                                    |
| `event_type`   | One of the categories below                                           |
| `companies`    | Names exactly as written, separated by `;`. Blank if none. Descriptions are not names: "Trump's media firm" counts as none |
| `tone`         | `positive`, `negative`, `neutral`, or `mixed`. Wording only, not market impact. If unsure, `neutral` |
| `is_fact`      | `true` if reported as having happened, `false` if rumor or speculation |
| `source`       | Where you found it: publisher or URL                                  |
| `event_at`     | When the event happened. Blank if unknown                             |
| `published_at` | When the headline was published                                       |
| `ingested_at`  | When you added it to this file                                        |

The last four columns are not scored. They are there because `CLAUDE.md` requires
them on every stored record.

Categories for `event_type`, each with an invented example:

Label what happened, not who it's about. "Regulators fine Acme $50 million" is
`legal_regulatory`, even though it's about a company, and "Acme's cloud service
goes down" is `product`, not `other`.

- `monetary_policy`: central bank decisions, such as interest rates.
  "Bank of Canada holds rates at 3%"
- `earnings`: company results and forecasts of them.
  "Acme's quarterly profit doubles"
- `corporate_action`: mergers, acquisitions, buybacks, and stock splits only,
  including rumored ones. "Acme to buy rival Globex for $2 billion"
- `product`: product launches, updates, recalls, and outages.
  "Acme's cloud service goes down for six hours"
- `partnership`: deals and collaborations between companies that are not a
  merger or acquisition. "Acme and Initech team up on battery research"
- `legal_regulatory`: lawsuits, fines, investigations, regulators, laws, and
  export rules. "Regulators fine Acme $50 million over data leak"
- `commodities`: price or supply of oil, gas, metals, or crops, whatever the
  cause. "Copper hits two-year high on mine strike"
- `geopolitical`: wars, sanctions, elections, and relations between countries.
  "Brazil and Argentina sign trade pact"
- `macro_data`: economic statistics, such as inflation or jobs.
  "German factory orders fall 3% in October"
- `other`: anything else, such as stock moves, strategy changes, or management
  changes. "Acme shares jump 8% in heavy trading"

In Excel, save as "CSV UTF-8 (Comma delimited)".

## Running it

- `uv run python -m axion.evaluate` scores `dev` and lists every mistake. Use it
  while changing the prompt.
- `uv run python -m axion.evaluate --split test` scores `test` and shows totals
  only. Use it rarely, to confirm a change that already helped on `dev`.

Each run is saved to `evals/runs/<timestamp>.json` (UTC time) with the git commit,
model name and digest (the ID of the exact model version), split, scores, and
timings. Commit the run files too, so the history is backed up.

Commit prompt and label changes before a run you want to compare later. Otherwise `uncommitted_changes` is `true`, and the
commit doesn't tell you exactly what was tested.

Only compare runs that used the same labels. Adding headlines changes the scores
even if the model and prompt stay the same.
