"""Isolation Forest, robust covariance and peer benchmarks, fitted on the dataset's claims.

Datasets below MIN_CLAIMS are too small to fit a model and get catalogue checks only,
unless separate reference claims are given to fit on.
"""

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.ensemble import IsolationForest

from .features import FEATURES, METRICS, MISSING_FLAGS, Z_LIMIT, add_peer_deviations

SEED = 42
MIN_CLAIMS = 10
MIN_COHORT = 30  # a procedure gets its own models only with at least this many claims
CONTAMINATION = 0.2  # assumed share of anomalous claims (no labelled validation set)
SUPPORT_FRACTION = 1 - CONTAMINATION
CHI2_QUANTILE = 0.975
DURATION_LIMIT = 2.0
EXPLAIN_LIMIT = 2.0
# Catalogue checks for small datasets. Assumed limits, not validated.
AMOUNT_RATIO_LIMIT = 1.25  # billed amount against package rate
STAY_EXCESS_LIMIT = 2.0  # days beyond the expected stay
DURATION_RATIO_LIMIT = 1.5  # surgery time against expected, either direction
REFERENCE_CONTAMINATION = 0.02  # forest threshold when fitted on normal claims only
LABELS = {
    "amount_log_ratio": "claimed amount",
    "excess_stay_days": "length of stay",
    "duration_log_ratio": "surgery duration",
}


def _covariance_distance(
    fit_on: np.ndarray, matrix: np.ndarray, support_fraction: float
) -> tuple[np.ndarray, str]:
    """Squared Mahalanobis distance of ``matrix``, and which estimator produced it."""
    try:
        with warnings.catch_warnings(), np.errstate(invalid="raise", divide="raise"):
            warnings.filterwarnings("error", message=".*not full rank.*")
            model = MinCovDet(support_fraction=support_fraction, random_state=SEED).fit(fit_on)
            if np.linalg.cond(model.covariance_) > 1e12:
                raise ValueError("ill-conditioned covariance")
            distance = model.mahalanobis(matrix)
        if not np.isfinite(distance).all():
            raise ValueError("non-finite distance")
        return distance, "mcd"
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, UserWarning):
        return LedoitWolf().fit(fit_on).mahalanobis(matrix), "ledoit_wolf_fallback"


def _fit_group(
    claims: pd.DataFrame,
    contamination: float,
    support_fraction: float,
    reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fit both models and score ``claims``.

    Fitting, imputation values and thresholds come from ``reference``, or from
    the claims themselves when no reference is given.
    """
    reference = claims if reference is None else reference
    fill = reference[FEATURES].median()

    def matrix(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        values = table[FEATURES].fillna(fill).fillna(0.0).to_numpy(dtype=float)
        # Indicators go to the forest only: a mostly-zero column makes covariance singular.
        return values, np.column_stack([values, table[MISSING_FLAGS].to_numpy(dtype=float)])

    values, forest_input = matrix(claims)
    fit_values, fit_forest_input = matrix(reference)
    # Both models sample by row position, so fit in a canonical order.
    order = np.lexsort(fit_forest_input.T)
    forest = IsolationForest(n_estimators=500, random_state=SEED).fit(fit_forest_input[order])
    score = -forest.score_samples(forest_input)
    both, method = _covariance_distance(
        fit_values[order], np.vstack([values, fit_values[order]]), support_fraction
    )
    distance, fit_distance = both[: len(values)], both[len(values) :]

    centre = np.median(fit_values, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(fit_values - centre), axis=0), 0.05)
    deviation = (values - centre) / spread

    result = pd.DataFrame(index=claims.index)
    result["forest_score"] = score
    result["score_varies"] = score.max() > score.min()
    result["forest_threshold"] = np.quantile(
        -forest.score_samples(fit_forest_input), 1 - contamination
    )
    result["mahalanobis_sq"] = distance
    # Used with reference claims, whose clipped features are far from normally distributed.
    result["reference_cutoff"] = np.quantile(fit_distance, CHI2_QUANTILE)
    result["covariance_method"] = method
    for position, feature in enumerate(FEATURES):
        result[f"{feature}_deviation"] = deviation[:, position]
    return result


def detect_anomalies(
    claims: pd.DataFrame,
    contamination: float = CONTAMINATION,
    support_fraction: float = SUPPORT_FRACTION,
    reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score every claim; ``claims`` comes from ``features.load_claims``.

    With ``reference`` (normal claims), the models are fitted on it instead of
    on the claims being scored.
    """
    if not 0 < contamination < 0.5:
        raise ValueError("contamination must be between 0 and 0.5")
    scored = add_peer_deviations(claims.reset_index(drop=True))
    if reference is not None:
        return _score_against_reference(scored, reference, contamination, support_fraction)
    if len(scored) < MIN_CLAIMS:
        return _catalogue_checks(scored)

    sizes = scored.groupby("procedure_code")["procedure_code"].transform("size")
    scored["model_cohort"] = scored["procedure_code"].where(sizes >= MIN_COHORT, "pooled")
    # Small procedures share one model fitted on every claim.
    pooled = _fit_group(scored, contamination, support_fraction)
    for code in scored.loc[scored["model_cohort"] != "pooled", "procedure_code"].unique():
        rows = scored["procedure_code"] == code
        pooled.loc[rows] = _fit_group(scored[rows], contamination, support_fraction)
    scored = scored.join(pooled)

    suspicious = _suspicious(scored)
    cutoff = chi2.ppf(CHI2_QUANTILE, len(FEATURES))
    scored["forest_flag"] = scored["score_varies"].astype(bool) & suspicious & (scored["forest_score"] >= scored["forest_threshold"])
    scored["covariance_flag"] = suspicious & (scored["mahalanobis_sq"] > cutoff)

    z_scores = []
    for metric in METRICS:
        for suffix in ("sd_z", "robust_z"):
            z = scored[f"{metric}_{suffix}"]
            # Only a short operation is also suspicious on the low side.
            z_scores.append(z.abs() if metric == "surgery_minutes" else z)
    scored["benchmark_z"] = pd.concat(z_scores, axis=1).max(axis=1).fillna(0).clip(lower=0)
    scored["benchmark_flag"] = scored["benchmark_z"] > Z_LIMIT
    # A billing limit, so it counts whether or not a model finds the claim unusual.
    scored["ceiling_flag"] = scored["claimed_amount"] > scored["package_ceiling"]
    scored["is_anomaly"] = scored["covariance_flag"] | scored["benchmark_flag"] | scored["ceiling_flag"]

    # Continuous form of the final decision: above 0.5 exactly when flagged.
    # A ranking score, not a probability.
    strength = np.maximum(
        (scored["mahalanobis_sq"] / cutoff).where(suspicious, 0.0),
        scored["benchmark_z"] / Z_LIMIT,
    )
    strength = np.fmax(strength, scored["claimed_amount"] / scored["package_ceiling"])
    scored["anomaly_score"] = strength / (1 + strength)

    incomplete = scored[MISSING_FLAGS].any(axis=1) | scored["package_ceiling"].isna()
    scored["needs_review"] = incomplete
    scored["risk_category"] = np.select(
        [
            scored["is_anomaly"] & scored["forest_flag"] & scored["covariance_flag"],
            scored["is_anomaly"],
            scored["forest_flag"] | scored["needs_review"],
        ],
        ["HIGH", "MEDIUM", "REVIEW"],
        default="LOW",
    )
    names = {
        "forest_flag": "Isolation Forest",
        "covariance_flag": "robust covariance",
        "benchmark_flag": "peer benchmark",
        "ceiling_flag": "package ceiling",
    }
    scored["detected_by"] = [
        ", ".join(name for column, name in names.items() if claim[column])
        for _, claim in scored.iterrows()
    ]
    scored["reason"] = [
        "" if claim["risk_category"] == "LOW" else _reason(claim) for _, claim in scored.iterrows()
    ]
    return scored


def _score_against_reference(
    claims: pd.DataFrame, reference: pd.DataFrame, contamination: float, support_fraction: float
) -> pd.DataFrame:
    """Fit on reference claims, then combine the models with the catalogue checks."""
    scored = _catalogue_checks(claims)
    broken = (_limit_strengths(scored) > 1).sum(axis=1)
    limit_score = scored["anomaly_score"]

    fits = []
    for code, group in scored.groupby("procedure_code"):
        peers = reference[reference["procedure_code"] == code]
        cohort = code if len(peers) >= MIN_COHORT else "pooled"
        peers = peers if cohort != "pooled" else reference
        if len(peers) < MIN_COHORT:
            raise ValueError(f"At least {MIN_COHORT} reference claims are needed, got {len(peers)}")
        fit = _fit_group(group, contamination, support_fraction, peers)
        fit["model_cohort"] = cohort
        fits.append(fit)
    fit = pd.concat(fits)
    scored = scored.drop(columns=scored.columns.intersection(fit.columns)).join(fit)

    suspicious = _suspicious(scored)
    cutoff = scored["reference_cutoff"]
    scored["forest_flag"] = suspicious & (scored["forest_score"] > scored["forest_threshold"])
    scored["covariance_flag"] = suspicious & (scored["mahalanobis_sq"] > cutoff)
    scored["is_anomaly"] = (broken > 0) | scored["covariance_flag"]

    model_strength = (scored["mahalanobis_sq"] / cutoff).where(suspicious, 0.0)
    scored["anomaly_score"] = np.maximum(limit_score, model_strength / (1 + model_strength))
    agree = scored["forest_flag"] & scored["covariance_flag"]
    scored["risk_category"] = np.select(
        [
            (broken >= 2) | (scored["is_anomaly"] & agree),
            scored["is_anomaly"],
            scored["forest_flag"] | scored["needs_review"],
        ],
        ["HIGH", "MEDIUM", "REVIEW"],
        default="LOW",
    )
    names = {
        "forest_flag": "Isolation Forest",
        "covariance_flag": "robust covariance",
        "limit_flag": "catalogue check",
    }
    scored["limit_flag"] = broken > 0
    scored["detected_by"] = [
        ", ".join(name for column, name in names.items() if claim[column])
        for _, claim in scored.iterrows()
    ]
    scored["reason"] = [
        _catalogue_reason(claim) or ("unusual against the reference claims" if claim["risk_category"] != "LOW" else "")
        for _, claim in scored.iterrows()
    ]
    return scored


def _suspicious(scored: pd.DataFrame) -> pd.Series:
    """A claim that differs only by a lower amount or shorter stay is not an anomaly."""
    return (
        (scored["amount_log_ratio_deviation"] > 0)
        | (scored["excess_stay_days_deviation"] > 0)
        | (scored["duration_log_ratio_deviation"].abs() > DURATION_LIMIT)
    )


def _limit_strengths(scored: pd.DataFrame) -> pd.DataFrame:
    """One column per limit, above 1 exactly when broken. NaN means unchecked."""
    duration = scored["surgery_minutes"] / scored["expected_duration_minutes"]
    return pd.DataFrame(
        {
            "amount": np.fmax(
                scored["claimed_amount"] / scored["package_ceiling"],
                scored["claimed_amount"] / scored["package_rate"] / AMOUNT_RATIO_LIMIT,
            ),
            "stay": scored["excess_stay_days"] / STAY_EXCESS_LIMIT,
            "duration": np.fmax(duration, 1 / duration) / DURATION_RATIO_LIMIT,
        }
    ).replace([np.inf, -np.inf], np.nan)


def _catalogue_checks(scored: pd.DataFrame) -> pd.DataFrame:
    """Compare each claim with its package's reference values; no model is fitted."""
    strengths = _limit_strengths(scored)
    broken = (strengths > 1).sum(axis=1)
    strength = strengths.max(axis=1).fillna(0)

    for column in ("forest_score", "forest_threshold", "mahalanobis_sq", "benchmark_z"):
        scored[column] = np.nan
    for column in ("forest_flag", "covariance_flag", "benchmark_flag"):
        scored[column] = False
    scored["model_cohort"], scored["covariance_method"] = "not_fitted", "not_fitted"
    scored["is_anomaly"] = broken > 0
    scored["anomaly_score"] = strength / (1 + strength)
    scored["needs_review"] = scored[MISSING_FLAGS].any(axis=1) | scored["package_ceiling"].isna()
    scored["risk_category"] = np.select(
        [broken >= 2, broken == 1, scored["needs_review"]], ["HIGH", "MEDIUM", "REVIEW"], default="LOW"
    )
    scored["detected_by"] = np.where(scored["is_anomaly"], "catalogue check", "")
    scored["reason"] = [_catalogue_reason(claim) for _, claim in scored.iterrows()]
    return scored


def _catalogue_reason(claim: pd.Series) -> str:
    """State which limits are broken and what could not be checked."""
    reasons = []
    amount, rate, ceiling = claim["claimed_amount"], claim["package_rate"], claim["package_ceiling"]
    if amount > ceiling:
        reasons.append(f"amount {amount:,.0f} exceeds the package ceiling {ceiling:,.0f}")
    if amount / rate > AMOUNT_RATIO_LIMIT:
        reasons.append(f"amount {amount:,.0f} is {amount / rate:.2f}x the package rate {rate:,.0f}")
    if claim["excess_stay_days"] > STAY_EXCESS_LIMIT:
        reasons.append(
            f"stay of {claim['stay_days']:.0f} days against {claim['expected_stay_days']:.0f} expected"
        )
    minutes, expected = claim["surgery_minutes"], claim["expected_duration_minutes"]
    if max(minutes / expected, expected / minutes) > DURATION_RATIO_LIMIT:
        reasons.append(f"surgery took {minutes:.0f} min against {expected:.0f} expected")
    unchecked = [
        label
        for label, value in (
            ("package rate", rate),
            ("package ceiling", ceiling),
            ("expected stay", claim["expected_stay_days"]),
            ("expected surgery time", expected),
        )
        if pd.isna(value)
    ]
    if unchecked:
        reasons.append(f"not checked, no reference value: {', '.join(unchecked)}")
    unread = [
        label
        for label, value in (("billed amount", amount), ("stay", claim["stay_days"]), ("surgery time", minutes))
        if pd.isna(value)
    ]
    if unread:
        reasons.append(f"missing from the claim: {', '.join(unread)}")
    return "; ".join(reasons)


def _reason(claim: pd.Series) -> str:
    """State what is abnormal about a claim that is not LOW risk."""
    reasons = []
    amount = claim["claimed_amount"]
    if amount > claim["package_ceiling"]:
        reasons.append(f"amount {amount:,.0f} exceeds the package ceiling {claim['package_ceiling']:,.0f}")
    for metric in METRICS:
        sd_z, robust_z = claim[f"{metric}_sd_z"], claim[f"{metric}_robust_z"]
        if metric == "surgery_minutes":
            breach = np.fmax(abs(sd_z), abs(robust_z)) > Z_LIMIT
        else:
            breach = np.fmax(sd_z, robust_z) > Z_LIMIT
        if breach:
            reasons.append(
                f"{metric.replace('_', ' ')} {claim[metric]:,.0f} against {claim[f'{metric}_level']} "
                f"median {claim[f'{metric}_median']:,.0f} (SD z {sd_z:+.1f}, robust z {robust_z:+.1f})"
            )
    descriptions = {
        "amount_log_ratio": f"amount is {amount / claim['package_rate']:.2f}x the package rate",
        "excess_stay_days": f"stay of {claim['stay_days']:.1f} days against "
        f"{claim['expected_stay_days']:.0f} expected",
        "duration_log_ratio": f"surgery took {claim['surgery_minutes']:.0f} min against "
        f"{claim['expected_duration_minutes']:.0f} expected",
    }
    known = [feature for feature in FEATURES if pd.notna(claim[feature])]
    reasons += [
        descriptions[feature]
        for feature in known
        if abs(claim[f"{feature}_deviation"]) > EXPLAIN_LIMIT
    ]
    reasons += [
        f"{label} cannot be verified, the claim or reference value is missing or invalid"
        for column, label in zip(MISSING_FLAGS, LABELS.values())
        if claim[column]
    ]
    if pd.isna(claim["package_ceiling"]):
        reasons.append("package ceiling missing or invalid, not checked")
    if not reasons and not known:
        reasons.append("no usable amount, stay or surgery value, check the claim data")
    elif not reasons:
        largest = max(known, key=lambda feature: abs(claim[f"{feature}_deviation"]))
        reasons.append(f"mildly unusual {LABELS[largest]}: {descriptions[largest]}")
    return "; ".join(reasons)


def to_findings(scored: pd.DataFrame) -> list[dict[str, Any]]:
    """Return findings for claims above LOW risk; REVIEW items are not fraud flags."""
    return [
        {
            "case_number": claim["claim_id"],
            "rule_id": "ANO001",
            "rule_name": "Statistical Anomaly",
            "fraud_flag": bool(claim["is_anomaly"]),
            "severity": "LOW" if claim["risk_category"] == "REVIEW" else claim["risk_category"],
            "explanation": f"{claim['risk_category']} - {claim['detected_by'] or 'data quality check'}: "
            f"{claim['reason']}.",
            "relevant_fields": [
                "package_amount_claimed",
                "admission_time",
                "discharge_time",
                "surgery_start_time",
                "surgery_end_time",
            ],
            "needs_review": bool(claim["needs_review"]),
            "anomaly_score": round(float(claim["anomaly_score"]), 3),
        }
        for _, claim in scored[scored["risk_category"] != "LOW"].iterrows()
    ]
