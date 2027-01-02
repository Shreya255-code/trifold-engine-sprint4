# Trifold Engine - Sprint 4, Member 2

```
pip install -r fraud_detection/requirements.txt
```

## Statistical anomaly detection

Install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) first and
make sure `tesseract` is on your PATH (it reads the bill images).

From the repository root, pointing at the unzipped document folder (one folder
per patient, each with `Discharge_Summary*.pdf` and `Bill_of_Supply.png`):

```powershell
python -m fraud_detection.anomaly.run path\to\documents --output-dir fraud_detection\results
```

Writes `anomaly_scores.csv`, `anomaly_findings.json`, `anomaly_evaluation.json`
and the extracted tables (`tables/`) to the output folder. A folder that already
has `claims.csv`, `procedures.csv` and `hospitals.csv` also works.

To enforce a dataset size, add `--expected-claims N` (for example 25). The run
stops before any model is fitted if the count differs.

### Sprint 4 documents (6 claims)

- One claim per patient, from the discharge summary of the billing hospital. The
  amount is the bill's grand total, which must equal the sum of its lines.
- With fewer than 10 claims no model is fitted. Each claim is compared with its
  package's reference values: over the ceiling, over 1.25x the package rate,
  more than 2 days over the expected stay, or surgery time over 1.5x (or under
  1/1.5 of) the expected time. These limits are assumptions.
- HIGH means two or more of amount, stay and surgery time are out of limits,
  MEDIUM one, REVIEW none but something could not be checked.
- `reference/procedures.csv` holds only the values stated in the dataset's
  mapping summary. **Fill in the blanks** (or pass `--procedures`) to check the
  rest. Blank values are never guessed.
- `reference/ground_truth.csv` labels the amount, stay and duration frauds and
  is only used for evaluation. The reference values come from the same summary
  as the labels, so the metrics do not measure accuracy.
- Identity, duplicate, unbundling, concurrent surgery, overlapping admission,
  referral and diagnosis frauds are outside this module.

### Fitting the models on synthetic normal claims (used for the stored results)

Six claims cannot show what is normal, so the models can instead be fitted on
made-up normal claims and then score the six real ones:

```powershell
python -m fraud_detection.anomaly.run path\to\documents --output-dir fraud_detection\results --synthetic-normal 100
```

- **The normal claims are invented** (`synthetic_normal_claims.csv`). Amounts
  vary about 5% around the package rate, surgery time about 12% around the
  expected time, and stay from 1 day under to 2 days over.
- This uses `reference/procedures_assumed.csv`. Its `*_source` columns say which
  values come from the dataset, which from the previous dataset's results, and
  which are **assumed**. Replace assumed values with real ones when available.
- Each procedure gets its own models. Thresholds come from the normal claims:
  the top 2% of Isolation Forest scores and the top 2.5% of covariance distances
  (the usual chi-square cut-off flags about a quarter of normal claims here).
  Peer benchmarks are not used.
- A claim is flagged if it breaks a catalogue limit or robust covariance flags
  it. HIGH: two limits broken, or flagged with both models agreeing. Isolation
  Forest alone gives REVIEW.
- `anomaly_evaluation.json` also gives the false alarm rate on unseen synthetic
  claims. This shows the models behave sensibly, not that they are accurate on
  real claims.
- Isolation Forest can miss a claim that is extreme in only one feature (an
  inflated bill with normal stay and surgery time), because it cannot split
  beyond the range it was trained on.

### Models fitted on the dataset (10 claims or more)

- Features: amount against package rate, excess stay days, surgery duration
  against expected. Missing or invalid values are marked and sent to review.
- Models: Isolation Forest and robust covariance, fitted only on the claims in
  the dataset. A procedure gets its own models from 30 claims; otherwise all
  claims share one. `ground_truth.csv` is only used for evaluation.
- Forest threshold: top 20% of scores (assumed contamination, as there is no
  labelled validation set). Change it with `--contamination`.
  `anomaly_evaluation.json` reports sensitivity; its metrics are exploratory
  and in-sample.
- `needs_review` marks every claim with missing or invalid data, flagged or not.
- `anomaly_score` is above 0.5 exactly when a claim is flagged; it ranks claims
  and is not a probability.
- If robust covariance cannot be fitted, Ledoit-Wolf is used and recorded in
  `covariance_method`.
- Invalid tables (missing columns, duplicate or unknown keys) stop the run.
- Missing-value indicators are inputs to Isolation Forest only; a mostly-zero
  column would make the covariance matrix singular.
- A claim that only has a lower amount or shorter stay is never flagged by a
  model. Surgery duration counts in either direction, beyond 2 robust units.
- A claim is flagged if robust covariance or the peer benchmark flags it, or if
  it is over the package ceiling.
- Benchmarks: same package in the district, else the state (5 valid values or
  more for that metric), else catalogue values only. A flag needs more than 3 standard deviations or
  3 robust (MAD) units.
- Risk: HIGH (flagged, both models agree), MEDIUM (flagged), REVIEW (one model
  Isolation Forest only, or incomplete data, not a fraud flag), LOW.

Limits: small datasets cannot validate a model, and there is no separate test
set.
