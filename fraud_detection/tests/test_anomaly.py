import numpy as np
import pandas as pd
import pytest

from fraud_detection.anomaly.detector import detect_anomalies, to_findings
from fraud_detection.anomaly.features import add_peer_deviations, engineer_features, load_claims
from fraud_detection.anomaly.run import evaluate_ground_truth, metrics

PROCEDURES = pd.DataFrame(
    [{"procedure_code": "P1", "package_rate": 100.0, "package_ceiling": 150.0,
      "expected_stay_days": 2, "expected_duration_minutes": 60}]
)


def _claims(amounts, **overrides):
    claims = PROCEDURES.loc[[0] * len(amounts)].reset_index(drop=True)
    claims["claim_id"] = [f"C{i}" for i in range(len(amounts))]
    claims["district"], claims["state"], claims["admission_type"] = "D", "S", "ELECTIVE"
    claims["claimed_amount"] = amounts
    claims["stay_days"], claims["surgery_minutes"] = 3.0, 60.0
    for column, value in overrides.items():
        claims[column] = value
    return engineer_features(claims)


def test_extreme_amount_is_flagged_with_explanation():
    scored = detect_anomalies(_claims([108, 109, 107, 110, 106, 111, 105, 108, 109, 400]))
    finding = next(f for f in to_findings(scored) if f["case_number"] == "C9")
    assert finding["severity"] == "HIGH" and finding["fraud_flag"]
    assert "exceeds the package ceiling" in finding["explanation"]
    assert "SD z" in finding["explanation"]


def test_missing_and_invalid_values_go_to_review():
    scored = detect_anomalies(_claims([108, np.inf] + [108] * 8, surgery_minutes=[np.nan] + [60.0] * 9))
    assert list(scored["risk_category"][:2]) == ["REVIEW", "REVIEW"]
    assert np.isfinite(scored["anomaly_score"]).all()
    assert "cannot be verified" in scored["reason"].iloc[0]


def test_low_amount_is_not_flagged():
    assert not detect_anomalies(_claims([40] + [108] * 9))["is_anomaly"].iloc[0]


def test_too_few_peers_falls_back_to_catalogue():
    scored = add_peer_deviations(_claims([100, 101, 500]))
    assert set(scored["benchmark_level"]) == {"catalogue"}
    assert scored["claimed_amount_sd_z"].isna().all()


def test_evaluation_guards():
    flags = ["forest_flag", "covariance_flag", "benchmark_flag", "is_anomaly"]
    scores = ["forest_score", "mahalanobis_sq", "benchmark_z", "anomaly_score"]
    scored = pd.DataFrame({"claim_id": ["C0"], **{c: [0.1] for c in scores}, **{f: [False] for f in flags}})
    assert metrics(pd.Series([False]), scored)["final"]["roc_auc"] is None
    with pytest.raises(ValueError):
        evaluate_ground_truth(scored, pd.DataFrame({"claim_id": ["C1"], "scenario": ["STANDARD_LEGITIMATE"]}))


def test_identical_claims_use_fallback_and_flag_nothing():
    scored = detect_anomalies(_claims([108] * 12))
    assert set(scored["covariance_method"]) == {"ledoit_wolf_fallback"}
    assert not scored["is_anomaly"].any() and not scored["forest_flag"].any()


def test_all_durations_missing():
    scored = detect_anomalies(_claims([108, 110] * 6, surgery_minutes=np.nan))
    assert np.isfinite(scored["anomaly_score"]).all()
    assert set(scored["risk_category"]) <= {"REVIEW", "MEDIUM", "HIGH"}


def test_score_agrees_with_decision():
    scored = detect_anomalies(_claims([108, 109, 107, 110, 106, 111, 105, 108, 109, 400]))
    assert (scored["is_anomaly"] == (scored["anomaly_score"] > 0.5)).all()


def test_too_few_claims_rejected():
    with pytest.raises(ValueError, match="At least"):
        detect_anomalies(_claims([108] * 3))


def _write_dataset(folder, claim_ids=("C1", "C2"), procedure="P1"):
    pd.DataFrame(
        {"claim_id": claim_ids, "procedure_code": procedure, "hospital_id": "H1",
         "admission_type": "ELECTIVE", "package_amount_claimed": [100, "abc"],
         "admission_time": "2025-01-02T08:00:00+05:30", "discharge_time": "2025-01-01T08:00:00+05:30",
         "surgery_start_time": None, "surgery_end_time": None}
    ).to_csv(folder / "claims.csv", index=False)
    PROCEDURES.to_csv(folder / "procedures.csv", index=False)
    pd.DataFrame({"hospital_id": ["H1"], "district": ["D"], "state": ["S"]}).to_csv(
        folder / "hospitals.csv", index=False
    )


def test_bad_values_are_marked_not_crashed(tmp_path):
    _write_dataset(tmp_path)
    claims = load_claims(tmp_path)
    assert claims["amount_missing"].tolist() == [False, True]
    assert claims["stay_missing"].all()


@pytest.mark.parametrize(
    "overrides, message",
    [({"claim_ids": ("C1", "C1")}, "duplicate claim_id"), ({"procedure": "P9"}, "unknown or blank")],
)
def test_invalid_keys_rejected(tmp_path, overrides, message):
    _write_dataset(tmp_path, **overrides)
    with pytest.raises(ValueError, match=message):
        load_claims(tmp_path)


def test_overflowing_ratio_is_marked_missing():
    claims = _claims([1e308], package_rate=1e-300)
    assert np.isnan(claims["amount_log_ratio"].iloc[0])
    assert claims["amount_missing"].iloc[0]


def test_flagged_incomplete_claim_still_needs_review():
    amounts = [108, 109, 107, 110, 106, 111, 105, 108, 109, 400]
    scored = detect_anomalies(_claims(amounts, surgery_minutes=[60.0] * 9 + [np.nan]))
    assert scored["is_anomaly"].iloc[9] and scored["needs_review"].iloc[9]
    assert scored["needs_review"].sum() == 1
