# Extraction Bench

When an LLM reads a financial statement and the numbers don't add up, should the system retry a few fields, change the prompt, switch models or ask a person?

Extraction Bench compares those decisions on the same documents. It includes a **Gymnasium environment**, **tabular Q-learning implemented in NumPy**, and a **Streamlit dashboard** that shows each decision alongside the extracted values.

**A real example.** On Tata Consumer's quarterly statement, the first extraction used profit before accounting for associates. Fixed retry rules kept those figures. The learned policy changed the prompt and recovered all three quarterly profits. The statement still failed an accounting check, so the system blocked automatic acceptance.

[Six-filing study](REAL_FILINGS.md) · [How the agent learns](Q_LEARNING.md) · [Routing exercises](ROUTING.md) · [Compare your own runs](#compare-your-own-runs)

## Run locally

Use Python 3.12 from the repository root. The dashboard, training loop, replay and tests run offline after installation. The bundled examples need no API key or local PDFs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) and try these views.

| View | What to try |
| --- | --- |
| **Real filings** | Select Tata Consumer Products. Switch between **Q-learning** and **Retry rules** and compare the three profit figures. Expand **Why this action?** to see the Q-values. |
| **Routing lab** | Start with seed 5. Choose **Targeted retry**, then **Accept**. Compare the total reward with immediate review. |
| **Q learning** | Watch six updates move credit back to an initially costly retry, then train a policy and inspect its decisions. |
| **Extraction benchmark** | Compare two saved pipelines field by field or upload your own JSON. |

<details>
<summary>Run the dashboard in Docker</summary>

```bash
docker build -t extraction-bench .
docker run --rm -p 127.0.0.1:8501:8501 extraction-bench
```

</details>

## How the system works

Each policy starts from the same first extraction. The agent chooses the next action using page quality, layout, validation status, remaining calls and the previous reading strategy. Reference values stay hidden until scoring.

```mermaid
flowchart TD
    Sim["Generated statement and simulated reads"] --> Checks
    Real["Recorded Result Beautifier reads"] --> Checks
    Checks["Check schema and accounting totals"] --> Policy["Choose an allowed action<br/>One pass, fixed rules or Q-learning"]
    Policy -->|Retry| Read["Target fields, change prompt or upgrade model"]
    Read -->|Response available| Checks
    Read -->|No recorded response| Incomplete["Mark incomplete"]
    Policy -->|Checks pass| Accept["Accept"]
    Policy --> Review["Send to review"]
    Accept --> Score["Score fields and report decisions"]
    Review --> Score
    Incomplete --> Score
    Labels["Reference amounts"] -.-> Score
```

[Validation rules](routing.py) block acceptance when a schema or accounting check fails. Each document gets at most two additional reads. The [Q-table](q_learning.py) learns from rewards in simulation, then stays fixed during evaluation. In an unseen state the agent requests human review. [Offline replay](filings.py) follows recorded responses and stops if the requested action has no evidence.

## Results on six real filings

The study uses saved, unedited first reads from [Result Beautifier](https://github.com/naitikkachhara9/result-beautifier) and recorded Gemini retries. We compared 12 amounts across three quarters per company, aligned columns by date and converted amounts to ₹ crore. Every policy had complete data through **at most one retry**.

| Policy | Matching values | Agreement | Filings accepted automatically |
| --- | ---: | ---: | ---: |
| One pass | 210 / 216 | 97.22% | 3 / 6 |
| Fixed retry rules | 210 / 216 | 97.22% | 3 / 6 |
| Q-learning | **213 / 216** | **98.61%** | **3 / 6** |

All three additional matches came from Tata Consumer. The policies accepted the same three filings, all of which matched every checked value. ITC also matched all 36 selected values, but its separate excise duty and discontinued operations prevented reconciliation.

Four stronger-model requests failed or timed out. Those decisions remain incomplete. The original reads lack comparable billing and timing data. This small retrospective sample cannot establish savings or predict performance on new companies.

[Read the protocol and failure log](REAL_FILINGS.md) · [Inspect the recorded decisions](filing_study.json)

## Training and evaluation in simulation

The agent trained for 30,000 episodes with seed 42. Each policy then saw the same 2,000 held-out synthetic statements. The reward favors correct acceptance and penalizes errors, review, extra calls, model cost and latency. The error probabilities and prices are simulation assumptions.

| Policy | Correct accepts | Incorrect accepts | Reviews | Simulated model cost | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: |
| One pass | 1,299 | 93 | 608 | $16.000 | 3.010 |
| Fixed retry rules | 1,716 | 100 | 184 | $25.104 | 5.428 |
| Q-learning | 1,774 | 41 | 185 | $36.774 | 5.965 |

Compared with fixed retries, Q-learning accepted **59 fewer incorrect outputs** and spent **$11.67 more** in simulation. The [worked example](Q_LEARNING.md) explains how changing the discount factor affects that trade-off.

### Reproduce the experiments

```bash
python filings.py
python train.py --episodes 30000 --seed 42 --save routing-table.json
python filings.py --table routing-table.json
python -m pytest -q
```

The first command summarizes the recorded decisions. The next two train a fresh table and use it to recompute the decisions from recorded observations. Use a new filename for each output. To remove future rewards from the learning target, try `python train.py --gamma 0`.

## Compare your own runs

[The scorer](benchmark.py) also works independently of the agent. Give every system the same document IDs and reference values. Supply a JSON array with one record per system and document, flat scalar fields and attempts in chronological order.

```json
[
  {
    "document": "example",
    "system": "model-a",
    "expected": {"revenue": 120},
    "attempts": [
      {"error": "timeout", "latency_ms": 1000, "cost_usd": 0.001},
      {"fields": {"revenue": 120}, "latency_ms": 370, "cost_usd": 0.002}
    ]
  }
]
```

This example scores one correct document, two attempts, 1,370 ms and $0.003. The scorer grades the last response and sums costs across **all** attempts. Missing telemetry stays null. Extra fields prevent a perfect document match. For routing experiments, read the separate decision report to see which documents went to review.

```bash
python benchmark.py results.json
python simulate.py --seed 5 --documents 1000 --export paired-routing.json
python benchmark.py paired-routing.json
```

<details>
<summary>Input details and the original three-document benchmark</summary>

Use a distinct system name for each model and prompt version. Optional `cached_tokens` count toward `input_tokens`. P50 and P95 use nearest rank over total recorded attempt time per document and exclude unrecorded backoff. The training command also accepts `--export new-attempts.json` for paired test records.

The separate [results.json](results.json) fixture compares calculated metrics across three known development statements. The model-calculated pipeline matched 101 of 210 fields. Transcription followed by Python reconciliation matched 210 of 210. The fixture contains one saved successful response per system and document, without full attempt histories. Use it for field comparisons only. To recreate it, run `python import_results.py DIRECTORY` on a directory containing `scores.json` and `phase2/scores.json`.

</details>

## Source statements

- **Development** — [Britannia · p. 1](https://media.britannia.co.in/Unaudited_Consolidated_Financial_Results_30_06_2025_39b4a39a66.pdf#page=1) · [Asian Paints · p. 11](https://www.asianpaints.com/content/dam/asianpaints/website/secondary-navigation/investors/announcements-pdfs/2025-2026/Outcome-of-Board-Meeting-in-accordance-with-the-SEBI-Listing-Obligations-and-Disclosure-Requirements-Regulations-2015-Financial-Results.pdf#page=11) · [Maruti Suzuki · p. 5](https://www.marutisuzuki.com/content/dam/arena-eds/corporate/pdf/company-reports/2026-2027/unaudited-financial-results-for-the-quarter-ended-30th-september-2026.pdf#page=5)
- **Follow-up** — [Tata Consumer Products · p. 12](https://www.tataconsumer.com/sites/g/files/gfwrlq316/files/2025-11/INTIMATION_OF_FINANCIAL_RESULTS_Q2_FY2025_26_0.pdf#page=12) · [ITC · p. 10](https://bsmedia.business-standard.com/_media/bs/data/announcements/bse/30102025/034b3483-cc42-48b8-9caa-27f962f6b8ca.pdf#page=10) · [Hindustan Unilever · p. 6](https://bsmedia.business-standard.com/_media/bs/data/announcements/bse/23102025/5869e86c-5ec8-4c51-9aff-adeefd944a79.pdf#page=6)
