import numpy as np
import pandas as pd
import pytest

from fraud_detection.anomaly.detector import detect_anomalies, to_findings
from fraud_detection.anomaly.features import add_peer_deviations, engineer_features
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
    scored = pd.DataFrame({"claim_id": ["C0"], "anomaly_score": [0.1], **{f: [False] for f in flags}})
    assert metrics(pd.Series([False]), scored)["roc_auc"] is None
    with pytest.raises(ValueError):
        evaluate_ground_truth(scored, pd.DataFrame({"claim_id": ["C1"], "scenario": ["STANDARD_LEGITIMATE"]}))
