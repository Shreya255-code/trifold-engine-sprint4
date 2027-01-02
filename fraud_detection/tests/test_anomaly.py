import numpy as np
import pandas as pd
import pytest

from fraud_detection.anomaly.detector import detect_anomalies, to_findings
from fraud_detection.anomaly.extract import check_bill, parse_summary
from fraud_detection.anomaly.features import add_peer_deviations, engineer_features, load_claims
from fraud_detection.anomaly.run import check_claim_count, evaluate_ground_truth, metrics
from fraud_detection.anomaly.synthetic import normal_claims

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
    assert set(scored["claimed_amount_level"]) == {"catalogue"}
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


def test_small_dataset_uses_catalogue_checks():
    scored = detect_anomalies(_claims([100, 140, 400], stay_days=[2.0, 2.0, 9.0]))
    assert list(scored["risk_category"]) == ["LOW", "MEDIUM", "HIGH"]
    assert set(scored["model_cohort"]) == {"not_fitted"}
    assert (scored["is_anomaly"] == (scored["anomaly_score"] > 0.5)).all()


def test_small_dataset_without_reference_values_goes_to_review():
    scored = detect_anomalies(_claims([500], package_rate=np.nan, package_ceiling=np.nan))
    assert scored["risk_category"].iloc[0] == "REVIEW" and not scored["is_anomaly"].iloc[0]
    assert "no reference value: package rate, package ceiling" in scored["reason"].iloc[0]


def test_bill_total_must_match_lines():
    text = "Fee FEE-1 1 95,000.00 0.00 95,000.00\nWard W-2 4 9,000.00 0.00 36,000.00"
    assert check_bill(text, "131,000.00") == 131000
    with pytest.raises(ValueError, match="add to"):
        check_bill(text, "13,000.00")


def test_summary_fields_are_parsed():
    record = parse_summary(
        {"Procedure (Code)": "Repair (ORIF)\n(ORTH-ORIF-04)", "Claim Reference": "CLM-1",
         "Admission Type": "ELECTIVE", "Admission Date": "01-Nov-2026",
         "Discharge Date": "10-Nov-2026",
         "Surgery Date & Time": "03-Nov-2026 09:00 AM - 01:40 PM (280\nmin)"},
        ["Some Hospital", "AB Road, Indore, MP 452008", "Reg. No: MP-1"],
    )
    assert record["procedure_code"] == "ORTH-ORIF-04"
    assert (record["district"], record["state"]) == ("Indore", "MP")
    assert record["surgery_end_time"] == "2026-11-03T13:40:00"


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


def test_state_fallback_when_district_values_are_missing():
    claims = _claims([108] * 12, surgery_minutes=[60.0] + [np.nan] * 5 + [60.0] * 6)
    claims["district"] = ["D"] * 6 + ["E"] * 6
    first = add_peer_deviations(claims).iloc[0]
    assert first["claimed_amount_level"] == "district"
    assert first["surgery_minutes_level"] == "state"


def test_row_order_does_not_change_results():
    claims = _claims([108, 109, 107, 135, 106, 111, 150, 108, 109, 240, 112, 104],
                     surgery_minutes=[60, 66, 54, 61, 80, 59, 60, 45, 62, 60, 58, 90])
    columns = ["forest_flag", "covariance_flag", "risk_category"]
    expected = detect_anomalies(claims).set_index("claim_id")[columns].sort_index()
    for seed in range(5):
        shuffled = detect_anomalies(claims.sample(frac=1, random_state=seed))
        pd.testing.assert_frame_equal(shuffled.set_index("claim_id")[columns].sort_index(), expected)


def test_messy_text_in_dataset(tmp_path):
    _write_dataset(tmp_path)
    claims = pd.read_csv(tmp_path / "claims.csv")
    claims["admission_type"], claims["district"] = " day_care ", "x"
    claims["package_amount_claimed"] = ["1,000", "100"]
    claims.to_csv(tmp_path / "claims.csv", index=False)
    loaded = load_claims(tmp_path)
    assert loaded["claimed_amount"].tolist() == [1000, 100]
    assert loaded["district"].tolist() == ["D", "D"]
    assert not loaded["duration_missing"].any()


def test_all_amounts_blank(tmp_path):
    _write_dataset(tmp_path, claim_ids=[f"C{i}" for i in range(2)])
    claims = pd.read_csv(tmp_path / "claims.csv")
    claims = pd.concat([claims] * 6, ignore_index=True)
    claims["claim_id"] = [f"C{i}" for i in range(12)]
    claims["package_amount_claimed"] = np.nan
    claims.to_csv(tmp_path / "claims.csv", index=False)
    scored = detect_anomalies(load_claims(tmp_path))
    assert scored["needs_review"].all() and np.isfinite(scored["anomaly_score"]).all()


def test_models_fitted_on_reference_claims():
    reference = normal_claims(PROCEDURES, 200)
    claims = _claims([100, 300, 100], stay_days=[2.0, 2.0, 12.0])
    scored = detect_anomalies(claims, contamination=0.02, reference=reference)
    assert list(scored["is_anomaly"]) == [False, True, True]
    assert list(scored["covariance_flag"]) == [False, True, True]
    # Isolation Forest cannot tell far outside the training range from its edge,
    # so only the ranking is guaranteed.
    assert scored["forest_score"].iloc[1:].min() > scored["forest_score"].iloc[0]
    assert (scored["is_anomaly"] == (scored["anomaly_score"] > 0.5)).all()


def test_scored_claims_do_not_change_the_fitted_models():
    reference = normal_claims(PROCEDURES, 100)
    claims = _claims([100, 300, 900])
    together = detect_anomalies(claims, contamination=0.02, reference=reference)
    alone = detect_anomalies(claims.iloc[:1], contamination=0.02, reference=reference)
    for column in ("forest_score", "mahalanobis_sq"):
        assert alone[column].iloc[0] == pytest.approx(together[column].iloc[0])


def test_synthetic_claims_need_complete_reference_values():
    with pytest.raises(ValueError, match="blank for: P1"):
        normal_claims(PROCEDURES.assign(package_rate=np.nan), 30)


@pytest.mark.parametrize("size", [3, 12])  # catalogue checks, and fitted models
@pytest.mark.parametrize(
    "column, value",
    [("package_ceiling", 0), ("package_ceiling", -5), ("expected_stay_days", -3)],
)
def test_invalid_reference_values_go_to_review_not_flagged(size, column, value):
    scored = detect_anomalies(_claims([108] * size, **{column: value}))
    assert not scored["is_anomaly"].any()
    assert scored["needs_review"].all()
    assert not scored["reason"].str.contains("exceeds|against -").any()


def test_zero_surgery_time_is_missing_not_short():
    claim = detect_anomalies(_claims([108] * 12, surgery_minutes=[0] + [60] * 11)).iloc[0]
    assert claim["duration_missing"] and claim["risk_category"] == "REVIEW"


def test_very_short_surgery_is_flagged():
    assert detect_anomalies(_claims([108] * 12, surgery_minutes=[1] + [60] * 11))["is_anomaly"].iloc[0]


@pytest.mark.parametrize(
    "amount, stay, minutes, flagged",
    [(125, 4, 90, False), (125, 4, 40, False), (126, 4, 90, True), (125, 5, 90, True),
     (125, 4, 91, True), (125, 4, 39, True)],
)
def test_catalogue_limit_boundaries(amount, stay, minutes, flagged):
    claim = detect_anomalies(_claims([amount], stay_days=stay, surgery_minutes=minutes)).iloc[0]
    assert claim["is_anomaly"] == flagged


@pytest.mark.parametrize("admission", ["ELECTIVE", "DAY_CARE"])
@pytest.mark.parametrize("size, with_reference", [(12, False), (3, False), (3, True)])
def test_claim_with_nothing_measurable_is_explained(admission, size, with_reference):
    claims = _claims([np.nan] * size, stay_days=np.nan, surgery_minutes=np.nan, admission_type=admission)
    reference = normal_claims(PROCEDURES, 100) if with_reference else None
    findings = to_findings(detect_anomalies(claims, reference=reference))
    assert len(findings) == size
    assert all(not f["fraud_flag"] and "missing" in f["explanation"] for f in findings)


def test_claim_count_is_checked_only_when_asked():
    claims = _claims([108] * 6)
    check_claim_count(claims, None)
    check_claim_count(claims, 6)
    with pytest.raises(ValueError, match="exactly 25 claims, the dataset has 6"):
        check_claim_count(claims, 25)


def test_ceiling_breach_is_flagged_when_no_model_catches_it():
    # Every claim is the same, so neither the models nor the peer benchmark stand out.
    scored = detect_anomalies(_claims([200] * 12))
    assert not scored["covariance_flag"].any() and not scored["benchmark_flag"].any()
    assert scored["is_anomaly"].all() and (scored["anomaly_score"] > 0.5).all()
    assert set(scored["detected_by"]) == {"package ceiling"}
    assert scored["reason"].str.contains("exceeds the package ceiling").all()


def test_amount_at_the_ceiling_is_not_a_breach():
    assert not detect_anomalies(_claims([150] * 12))["is_anomaly"].any()
