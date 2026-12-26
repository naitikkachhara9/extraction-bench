# Extraction benchmark

Compare two or more extraction systems against the same document labels. Inspect the exact fields that changed, distinguish broken output from incorrect values, and count failed attempts in cost.

Use Python 3.12. All dashboard pages and tests run offline after installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python benchmark.py results.json
python -m pytest -q
python -m streamlit run app.py
```

## Routing lab

Open **Routing lab** in the sidebar and act as the policy for one synthetic quarterly statement. Decide whether to accept the result, retry specific fields, change the prompt, use a stronger model or send it to a reviewer. Replay the same document to compare your decisions with two fixed policies.

Try seed **5** first. Choose **Targeted retry**, then **Accept**. The retry has a negative reward, yet the two decisions together beat immediate review. [Follow the worked example](ROUTING.md) to see how the reward, costs and hidden answers fit together.

Run both policies on the same 1,000 synthetic documents and optionally inspect the exported attempts in the original benchmark.

```bash
python simulate.py --seed 5 --documents 1000 --export /tmp/paired-routing.json
python benchmark.py /tmp/paired-routing.json
```

The export needs a new filename. The benchmark scores the last machine output, even for documents sent to review. Use the routing report for correct accepts, incorrect accepts and reviews. All simulated prices, timings and errors are assumptions. The experiment never reads the real filings below.

## Q-learning from scratch

Open **Q learning** in the sidebar. Step through six updates, train the agent and inspect its choices on individual statements. The agent learns which extraction action to take. The underlying model responses are simulated. [Follow the maths and code](Q_LEARNING.md).

```bash
python train.py --episodes 30000 --seed 42
python train.py --gamma 0
```

In a run with training seed 42, all three policies received the same 2,000 held-out synthetic documents. The learned policy spent an extra $11.67 in simulated calls and accepted 59 fewer wrong outputs than the fixed retry rules. The choice depends on how costly a mistake is.

| Policy | Correct accepts | Wrong accepts | Reviews | Simulated model cost | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: |
| One pass | 1,299 | 93 | 608 | $16.000 | 3.010 |
| Retry rules | 1,716 | 100 | 184 | $25.104 | 5.428 |
| Q-learning | 1,774 | 41 | 185 | $36.774 | 5.965 |

Use `--save new-table.json` to save the table, settings, learning curve and metrics. Use `--export new-attempts.json` for paired test records compatible with `benchmark.py`. Both flags require a new filename.

## Six real quarterly statements

Open **Real filings** in the sidebar, or run `python filings.py`. This replays the recorded Result Beautifier extractions and Gemini retries. No keys or PDFs are needed. To recompute the routing decisions from a saved model, run `python filings.py --table new-table.json`.

After at most one retry, the learned route matched 213 of 216 reference values. The rule-based route matched 210. All three additional matches were Tata Consumer profit figures. Each policy accepted the same three filings. Stronger-model requests returned service errors, so the full paths are incomplete. [Read the protocol, failure log and limitations](REAL_FILINGS.md).

## Recorded comparison

The included data contains the final single-page outputs of two Result Beautifier pipelines using Gemini 3.5 Flash Lite. Each used the same three consolidated quarterly tables. Both versions were scored with the same field definitions and rounded to two decimals before import.

| Pipeline | Fields matching | Fully matching documents |
| --- | ---: | ---: |
| Model-calculated metrics | 101/210 | 0/3 |
| Transcription and Python reconciliation | 210/210 | 3/3 |

The sample was used to guide development. These are regression results on known filings. There are no billing, caching, latency or failed-attempt traces in the imported single-page records, so use them only for field comparisons. Each record contains one saved successful response, even when a request required a retry.

## Input

```mermaid
flowchart LR
  Runs[Model or pipeline records] --> Pair[Pair documents and validate labels]
  Pair --> Last[Score final response]
  Pair --> All[Sum usage over attempts]
  All --> Summary[Cost per perfect document]
  Last --> Summary
  Last --> Evidence[Field differences]
```

Use a JSON array of records. Use a distinct system name for each model and prompt version. Flatten labels to strings mapped to JSON scalars. Order attempts chronologically. The following values are illustrative.

```json
[{"document":"example","system":"model-a","expected":{"revenue":120},
  "attempts":[{"fields":{"revenue":120},"latency_ms":370,"cost_usd":0.002,"input_tokens":950,"cached_tokens":500}]}]
```

A failed request has an error field. Costs are in USD. Cached inputs count toward total input tokens. Missing telemetry produces nulls. P50 and P95 use nearest rank over total recorded attempt time per document, excluding unrecorded backoff. Perfect output requires exactly the expected keys and values. Extra keys disqualify a document even if individual fields match. Pass the directory containing both score files to `python import_results.py DIRECTORY` to recreate the fixture.

## Public reference tables
- [Britannia · page 1](https://media.britannia.co.in/Unaudited_Consolidated_Financial_Results_30_06_2025_39b4a39a66.pdf#page=1)
- [Asian Paints · page 11](https://www.asianpaints.com/content/dam/asianpaints/website/secondary-navigation/investors/announcements-pdfs/2025-2026/Outcome-of-Board-Meeting-in-accordance-with-the-SEBI-Listing-Obligations-and-Disclosure-Requirements-Regulations-2015-Financial-Results.pdf#page=11)
- [Maruti Suzuki · page 5](https://www.marutisuzuki.com/content/dam/arena-eds/corporate/pdf/company-reports/2026-2027/unaudited-financial-results-for-the-quarter-ended-30th-september-2026.pdf#page=5)

Build with `docker build -t extraction-bench .` and run with `docker run --rm -p 127.0.0.1:8501:8501 extraction-bench`.
