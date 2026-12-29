"""Isolation Forest and robust covariance on the dataset's claims, plus peer benchmarks."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.ensemble import IsolationForest

from .features import FEATURES, METRICS, Z_LIMIT, add_peer_deviations

SEED = 42
MIN_CLAIMS = 10
FOREST_THRESHOLD = 0.5
CHI2_QUANTILE = 0.975
SUPPORT_FRACTION = 0.8  # assumes at most ~20% of claims are anomalous
EXPLAIN_LIMIT = 2.0
LABELS = {
    "amount_log_ratio": "claimed amount",
    "excess_stay_days": "length of stay",
    "duration_log_ratio": "surgery duration",
}


def _covariance(matrix: np.ndarray):
    try:
        model = MinCovDet(support_fraction=SUPPORT_FRACTION, random_state=SEED).fit(matrix)
        if np.linalg.matrix_rank(model.covariance_) < matrix.shape[1]:
            raise ValueError("singular covariance")
    except ValueError:
        model = LedoitWolf().fit(matrix)
    return model


def detect_anomalies(claims: pd.DataFrame) -> pd.DataFrame:
    """Score every claim; ``claims`` comes from ``features.load_claims``."""
    if len(claims) < MIN_CLAIMS:
        raise ValueError(f"At least {MIN_CLAIMS} claims are needed")
    scored = add_peer_deviations(claims)
    matrix = scored[FEATURES].fillna(scored[FEATURES].median()).fillna(0).to_numpy()
    centre = np.median(matrix, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(matrix - centre), axis=0), 0.05)
    deviation = (matrix - centre) / spread

    forest = IsolationForest(n_estimators=500, random_state=SEED).fit(matrix)
    scored["forest_score"] = -forest.score_samples(matrix)
    scored["mahalanobis_sq"] = _covariance(matrix).mahalanobis(matrix)
    # Ranks put both models on one scale without labels.
    scored["anomaly_score"] = (
        scored["forest_score"].rank(pct=True) + scored["mahalanobis_sq"].rank(pct=True)
    ) / 2
    scored["forest_flag"] = scored["forest_score"] > FOREST_THRESHOLD
    scored["covariance_flag"] = scored["mahalanobis_sq"] > chi2.ppf(CHI2_QUANTILE, len(FEATURES))

    # A claim that differs only by a lower amount or shorter stay is not an anomaly.
    suspicious = (deviation[:, 0] > 0) | (deviation[:, 1] > 0) | (deviation[:, 2] != 0)
    scored["forest_flag"] &= suspicious
    scored["covariance_flag"] &= suspicious

    scored["benchmark_flag"] = False
    for metric in METRICS:
        for suffix in ("sd_z", "robust_z"):
            values = scored[f"{metric}_{suffix}"]
            # Only a short operation is also suspicious on the low side.
            values = values.abs() if metric == "surgery_minutes" else values
            scored["benchmark_flag"] |= values > Z_LIMIT

    scored["is_anomaly"] = scored["covariance_flag"] | scored["benchmark_flag"]
    incomplete = scored[["amount_missing", "stay_missing", "duration_missing"]].any(axis=1)
    single_model = scored["forest_flag"] | scored["covariance_flag"]
    scored["risk_category"] = np.select(
        [
            scored["is_anomaly"] & scored["forest_flag"] & scored["covariance_flag"],
            scored["is_anomaly"],
            single_model | incomplete,
        ],
        ["HIGH", "MEDIUM", "REVIEW"],
        default="LOW",
    )
    scored["detected_by"] = [
        ", ".join(
            name
            for column, name in (
                ("forest_flag", "Isolation Forest"),
                ("covariance_flag", "robust covariance"),
                                    ("benchmark_flag", "peer benchmark"),
            )
            if claim[column]
        )
        for _, claim in scored.iterrows()
    ]
    scored["reason"] = [
        "" if claim["risk_category"] == "LOW" else _reason(claim, deviation[position])
        for position, (_, claim) in enumerate(scored.iterrows())
    ]
    return scored


def _reason(claim: pd.Series, deviation: np.ndarray) -> str:
    """State what is abnormal, for every detection method."""
    reasons = []
    amount = claim["claimed_amount"]
    if amount > claim["package_ceiling"]:
        reasons.append(f"amount {amount:,.0f} exceeds the package ceiling {claim['package_ceiling']:,.0f}")
    for metric in METRICS:
        sd_z, robust_z = claim.get(f"{metric}_sd_z", np.nan), claim.get(f"{metric}_robust_z", np.nan)
        if max(abs(sd_z), abs(robust_z)) > Z_LIMIT:
            reasons.append(
                f"{metric.replace('_', ' ')} {claim[metric]:,.0f} against {claim['benchmark_level']} "
                f"median {claim[f'{metric}_median']:,.0f} (SD z {sd_z:+.1f}, robust z {robust_z:+.1f})"
            )
    descriptions = {
        "amount_log_ratio": f"amount is {amount / claim['package_rate']:.2f}x the package rate",
        "excess_stay_days": f"stay of {claim['stay_days']:.1f} days against {claim['expected_stay_days']:.0f} expected",
        "duration_log_ratio": f"surgery took {claim['surgery_minutes']:.0f} min against "
        f"{claim['expected_duration_minutes']:.0f} expected",
    }
    reasons += [
        descriptions[feature]
        for feature, value in zip(FEATURES, deviation)
        if abs(value) > EXPLAIN_LIMIT and pd.notna(claim[feature])
    ]
    reasons += [
        f"{label} missing or invalid, cannot be verified"
        for column, label in zip(("amount_missing", "stay_missing", "duration_missing"), LABELS.values())
        if claim[column]
    ]
    if not reasons:
        largest = FEATURES[int(np.argmax(np.abs(deviation)))]
        reasons.append(f"mildly unusual {LABELS[largest]}: {descriptions[largest]}")
    return "; ".join(reasons)


def to_findings(scored: pd.DataFrame) -> list[dict[str, Any]]:
    """Return findings in the Member 1 format; REVIEW items are not fraud flags."""
    return [
        {
            "case_number": claim["claim_id"],
            "rule_id": "ANO001",
            "rule_name": "Statistical Anomaly",
            "fraud_flag": bool(claim["is_anomaly"]),
            "severity": "LOW" if claim["risk_category"] == "REVIEW" else claim["risk_category"],
            "explanation": f"{claim['risk_category']} - {claim['detected_by'] or 'data quality check'}: {claim['reason']}.",
            "relevant_fields": [
                "package_amount_claimed",
                "admission_time",
                "discharge_time",
                "surgery_start_time",
                "surgery_end_time",
            ],
            "anomaly_score": round(float(claim["anomaly_score"]), 3),
        }
        for _, claim in scored[scored["risk_category"] != "LOW"].iterrows()
    ]
