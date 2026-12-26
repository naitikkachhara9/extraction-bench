# From simulated rewards to real statement pages

The question is whether the policy trained on synthetic examples chooses useful actions on real filings. It cannot extract a number itself. Its action determines which reading strategy runs next. The model that reads the page, the local accounting checks and the reference labels have different jobs.

## What happened

Every policy received the same saved first read for each PDF. The table compares the last available extraction after **at most one retry**, the last point with complete paired evidence. One pass keeps its initial values. Matching means exact agreement on a preselected set of 36 figures per document, including documents later held for review.

| Filing | Consolidated page | One pass | Retry rules | Q-learning | Learned route |
| --- | ---: | ---: | ---: | ---: | --- |
| Britannia | 1 | 36 | 36 | 36 | Accept |
| Asian Paints | 11 | 36 | 36 | 36 | Accept |
| Maruti Suzuki | 5 | 36 | 36 | 36 | Accept |
| Tata Consumer Products | 12 | 33 | 33 | 36 | Change prompt → upgrade unavailable |
| ITC | 10 | 36 | 36 | 36 | Change prompt → review |
| Hindustan Unilever | 6 | 33 | 33 | 33 | Targeted retry → review |
| **Total** | | **210/216** | **210/216** | **213/216** | **3 accepted, 2 review, 1 incomplete** |

The first three companies informed Result Beautifier development. On the three follow-up filings alone, Q-learning matched 105/108 and the fixed policies matched 102/108. All three follow-up documents remained blocked. The layouts and prior errors were already known when the adapter and alternate prompt were written. This small, retrospective test cannot establish an improvement on new companies.

- **Tata Consumer** adds equity-accounted results after tax. The targeted patch retained the pre-associate profit figures. The alternate prompt returned consolidated profits of ₹406.51, ₹331.75 and ₹367.21 crore. Those three corrections explain the entire difference. The accounting engine still treats the associate result as pre-tax and mishandles signed tax charges.
- **ITC** had 36 matches on its first read. Separate excise duty and discontinued operations exceed the accounting schema. The latest expense difference is ₹1,754.23 crore. A perfect score on selected cells does not mean the report reconciles.
- **Hindustan Unilever** presents operating revenue as three lines. The original extraction missed other operating revenue. The targeted retry resolved unreadable optional rows, exposing a ₹180 crore income mismatch in the latest quarter. All three revenue mismatches remained. No manually corrected HUL data was used.

## How to reproduce the policy comparison

Run these commands after installing Extraction Bench.

```bash
python filings.py
python train.py --seed 42 --episodes 30000 --save frozen.json
python filings.py --table frozen.json
python -m pytest -q
```

The bundled [study](filing_study.json) contains the source URLs, file and page-image digests, normalized evidence, paths, admissible Q-values, retry telemetry and request failures. The original Phase 2 table was loaded read-only. The replay can use other tables too. If an action has no recorded response for that path, the result is marked unobserved. Replaying a different policy on this archive does not create counterfactual model outputs.

## Inputs and safeguards

1. Result Beautifier selects and renders one consolidated page per original PDF. The local adapter requires the selected page and page count to agree with the saved response. It checks that the archived transcription is unedited. Only the six official or publicly distributed financial statement pages are in scope.
2. All six pages were legible on inspection. A simple rule flags quarterly headings that are not in descending date order, as in ITC and HUL. Page legibility was assessed manually.
3. Observations include missing rows, schema validity, reconciliation failure, remaining calls, last strategy and the two page flags. The arithmetic check comes from Result Beautifier's four controls. The live adapter does not apply the simulator's simplified profit equation. Invalid outputs cannot be accepted.
4. A targeted retry patches only requested rows while checking the basis, units and column identities. An alternate prompt rereads the page with generic instructions about signed values, column order and group profit. An upgrade requests a stronger model using the original full-page transcription schema. The Q-table never receives reference figures. References are loaded separately for grading after routing.
5. The 12 common quantities are operating revenue, other income, total income, materials, purchases, inventory movement, employee benefits, finance costs, depreciation, total expenses, profit before tax and profit for the period. Compare the latest, preceding and prior-year quarters by their end dates. Ignore interim and year columns. Normalize original units in decimal arithmetic, including dividing the Maruti million amounts by ten to obtain crore. The three development filings use additional printed total-income controls, transcribed from the PDFs. This scoring set differs from the earlier 210-field calculated-metric benchmark.

## What the requests tell us

The six saved first responses used Gemini 3.5 Flash Lite. Two policies requested the same reread for ITC and HUL, so those responses are shared. The four distinct successful retries used the same Lite model. Result Beautifier supplied the schema and the page images. The simulator supplied no values, delays or costs.

| Returned retry | Tokens reported | Measured time |
| --- | ---: | ---: |
| Tata Consumer targeted | 2,525 | 6.254 s |
| Tata Consumer alternate prompt | 3,054 | 6.684 s |
| ITC alternate prompt | 3,134 | 8.253 s |
| HUL targeted | 1,893 | 6.126 s |

The stronger model, Gemini 3.8 Flash, returned two HTTP 503 errors and one HTTP 504 for Tata Consumer and one HTTP 504 for HUL. The Tata upgrade was identical for both policies, including its page and prompt. Failures are logged separately from completed reads. One failed request lacks a timing measurement. Q-learning requested one upgrade and the rules requested two. There is no successful stronger-model result to score. A safe operational fallback would send incomplete paths to review.

Archived first reads lack comparable request telemetry. The reported latency and token totals cover only successful retries. They exclude the failed calls, first reads and human effort. No end-to-end price, latency improvement, savings or real-world reward is inferred.

## Optional reconstruction with the original local inputs

The dashboard runs without these dependencies. Reconstruction uses the local Result Beautifier Python package at revision `734fcc7`, a local validation archive and a saved Q-table. The archive has `pdfs/`, `phase2/raw/`, `reference.json`, `sources.json` and `held-out/` with its own PDFs, sources, references and unedited runs. Keep private caches outside the repository.

```bash
python -m pip install -r requirements-filings.txt
PYTHONPATH=/path/to/result-beautifier python collect_filings.py \
  /path/to/result-beautifier-validation frozen.json \
  --cache /path/to/local-retry-cache --output new-study.json
python filings.py --study new-study.json
```

This command is offline by default. Missing responses stay unobserved. A new live run requires an explicit positive `--live-budget` of at most eight requests per invocation and a `GOOGLE_API_KEY` in the environment. The collector sends just the selected public page image, request schema and instructions to Gemini. Charges can apply. The cache key includes the image hash, prompt, schema, model and retry depth. Preserve the same cache across runs, choose a new output filename and track the cumulative request count when resuming.
