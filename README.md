# Trifold Engine - Sprint 4, Member 2

```
pip install -r fraud_detection/requirements.txt
```

## Statistical anomaly detection

From the repository root, pointing at the folder with `claims.csv`,
`procedures.csv`, `hospitals.csv` and (optionally) `ground_truth.csv`:

```powershell
python -m fraud_detection.anomaly.run path\to\dataset --output-dir fraud_detection\results
```

Writes `anomaly_scores.csv`, `anomaly_findings.json` and
`anomaly_evaluation.json` to the output folder.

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
- Benchmarks: same package in the district, else the state (5 valid values or
  more for that metric), else catalogue values only. A flag needs more than 3 standard deviations or
  3 robust (MAD) units.
- Risk: HIGH (flagged, both models agree), MEDIUM (flagged), REVIEW (one model
  Isolation Forest only, or incomplete data, not a fraud flag), LOW.

Limits: 25 claims are too few to validate a model. There is no separate test
set, and the covariance settings were chosen after seeing this data, so the
metrics describe this dataset only.
