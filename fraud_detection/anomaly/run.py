"""Score a claims dataset and evaluate the detector."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .detector import (
    CONTAMINATION,
    MIN_CLAIMS,
    REFERENCE_CONTAMINATION,
    detect_anomalies,
    to_findings,
)
from .extract import REFERENCE_DIR, extract_dataset
from .features import METRICS, load_claims
from .synthetic import SEED as SYNTHETIC_SEED, normal_claims

# Scenarios that show up in amount or duration; the others belong to rules or graphs.
STATISTICAL_SCENARIOS = {
    "EXTREME_BILL_WITHIN_PACKAGE_CEILING",
    "UNUSUALLY_LONG_STAY",
    "PACKAGE_CEILING_VIOLATION",
    "REFERRAL_PATTERN_PLUS_HIGH_BILL",
    "REFERRAL_PATTERN_PLUS_PACKAGE_VIOLATION",
}
OTHER_SCENARIOS = {
    "COSTLY_SURGERY_LOOKALIKE",
    "SECOND_EYE_CATARACT_LOOKALIKE",
    "NIGHT_EMERGENCY_LOOKALIKE",
    "MEDICAL_MISMATCH",
    "STANDARD_LEGITIMATE",
    "OVERLAPPING_SURGERIES_PAIR",
    "REPEAT_DIALYSIS_WITHIN_LIMIT",
    "ORIGINAL_DUPLICATE_BASELINE",
    "REPEATED_REFERRAL_DESTINATION",
    "DUPLICATE_CLAIM_SUBMISSION",
}


DETECTORS = (
    ("isolation_forest", "forest_flag", "forest_score"),
    ("robust_covariance", "covariance_flag", "mahalanobis_sq"),
    ("peer_benchmark", "benchmark_flag", "benchmark_z"),
    ("final", "is_anomaly", "anomaly_score"),
)


def metrics(actual: pd.Series, scored: pd.DataFrame) -> dict:
    """Report each detector and the final decision separately."""
    report = {"claims": len(scored), "positives": int(actual.sum())}
    both_classes = actual.nunique() == 2
    # Models that were not fitted have no scores and are left out.
    for name, flag, score in (d for d in DETECTORS if scored[d[2]].notna().all()):
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, scored[flag], average="binary", zero_division=0
        )
        report[name] = {
            "flagged": int(scored[flag].sum()),
            "precision": round(float(precision), 3),
            "recall": round(float(recall), 3),
            "f1": round(float(f1), 3),
        }
        for key, function in (("pr_auc", average_precision_score), ("roc_auc", roc_auc_score)):
            report[name][key] = round(float(function(actual, scored[score])), 3) if both_classes else None
    return report


def sensitivity(
    claims: pd.DataFrame, truth: pd.DataFrame | None, contamination: float = CONTAMINATION
) -> list[dict]:
    """Show how flags change with the contamination and support-fraction assumptions."""
    rows = []
    for setting, values in (("contamination", sorted({0.1, 0.15, 0.2, 0.25, contamination})), ("support_fraction", (0.75, 0.8, 0.9))):
        column = "forest_flag" if setting == "contamination" else "is_anomaly"
        for value in values:
            scored = detect_anomalies(claims, **{"contamination": contamination, setting: value})
            row = {"setting": setting, "value": value, "measured": column, "flagged": int(scored[column].sum())}
            if truth is not None:
                result = evaluate_ground_truth(scored, truth)
                name = "isolation_forest" if column == "forest_flag" else "final"
                row.update({key: result[name][key] for key in ("precision", "recall")})
            rows.append(row)
    return rows


def evaluate_ground_truth(scored: pd.DataFrame, truth: pd.DataFrame) -> dict:
    absent = {"claim_id", "scenario"} - set(truth.columns)
    if absent:
        raise ValueError(f"ground_truth.csv is missing columns: {', '.join(sorted(absent))}")
    truth = truth.assign(claim_id=truth["claim_id"].astype(str).str.strip())
    unlabelled = set(scored["claim_id"]) ^ set(truth["claim_id"])
    unknown = set(truth["scenario"]) - STATISTICAL_SCENARIOS - OTHER_SCENARIOS
    if unlabelled or unknown:
        raise ValueError(f"Ground truth incomplete: claims {sorted(unlabelled)}, scenarios {sorted(unknown)}")
    merged = scored.merge(truth, on="claim_id", validate="one_to_one")
    return metrics(merged["scenario"].isin(STATISTICAL_SCENARIOS), merged)


def check_claim_count(claims: pd.DataFrame, expected: int | None) -> None:
    """Stop on a wrong dataset size; records are never added, copied or dropped."""
    if expected is not None and len(claims) != expected:
        raise ValueError(f"Expected exactly {expected} claims, the dataset has {len(claims)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="patient document folders, or CSV tables")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "processed",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        help="assumed share of anomalous claims, sets the Isolation Forest threshold "
        f"(default: {CONTAMINATION}, or {REFERENCE_CONTAMINATION} with --synthetic-normal)",
    )
    parser.add_argument(
        "--procedures",
        type=Path,
        help="package reference table to use with document folders (default: reference/procedures.csv)",
    )
    parser.add_argument(
        "--synthetic-normal",
        type=int,
        metavar="N",
        help="fit the models on N made-up normal claims per procedure (at least 30) "
        "and score the real claims against them",
    )
    parser.add_argument(
        "--expected-claims",
        type=int,
        metavar="N",
        help="stop unless the dataset has exactly N claims (not checked by default)",
    )
    args = parser.parse_args()
    synthetic = args.synthetic_normal
    if synthetic is not None and synthetic < 30:
        parser.error("--synthetic-normal must be at least 30")
    if args.contamination is None:
        args.contamination = REFERENCE_CONTAMINATION if synthetic else CONTAMINATION
    if synthetic and args.procedures is None:
        args.procedures = REFERENCE_DIR / "procedures_assumed.csv"
    if not 0 < args.contamination < 0.5:
        parser.error("--contamination must be between 0 and 0.5")
    try:
        data_dir, truth_path = args.data_dir, args.data_dir / "ground_truth.csv"
        if not (data_dir / "claims.csv").is_file():
            data_dir = extract_dataset(args.data_dir, args.output_dir / "tables", args.procedures)
            if not truth_path.is_file():
                truth_path = REFERENCE_DIR / "ground_truth.csv"
        claims = load_claims(data_dir)
        check_claim_count(claims, args.expected_claims)
        reference = None
        if synthetic:
            procedures = pd.read_csv(data_dir / "procedures.csv")
            reference = normal_claims(procedures, synthetic)
        scored = detect_anomalies(claims, contamination=args.contamination, reference=reference)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    columns = ["claim_id", "procedure_code", "district", "claimed_amount", "stay_days",
               "surgery_minutes", "model_cohort",
               "covariance_method", "needs_review"]
    columns += [c for c in scored.columns if c.endswith(("_level", "_peers", "_sd_z", "_robust_z", "_missing", "_flag"))]
    columns += [c for c in ["reference_cutoff"] if c in scored.columns]
    columns += ["forest_score", "forest_threshold", "mahalanobis_sq", "benchmark_z",
                "anomaly_score", "is_anomaly", "risk_category", "detected_by", "reason"]
    scored[columns].sort_values("anomaly_score", ascending=False).round(3).to_csv(
        args.output_dir / "anomaly_scores.csv", index=False
    )
    findings = to_findings(scored)
    (args.output_dir / "anomaly_findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    for finding in findings:
        print(f"{finding['case_number']} {finding['explanation']}")

    fitted = synthetic is None and len(claims) >= MIN_CLAIMS
    truth = pd.read_csv(truth_path, encoding="utf-8-sig") if truth_path.exists() else None
    report = {
        "metrics_note": "Exploratory, in-sample: models are fitted and evaluated on the same claims "
        "with no separate validation or test set."
        if fitted
        else f"Only {len(claims)} claims, fewer than {MIN_CLAIMS}: no model fitted, catalogue checks only. "
        "These metrics are a consistency check, not a measure of accuracy.",
        "assumed_contamination": args.contamination if fitted else None,
        "benchmark_coverage": {
            metric: scored[f"{metric}_level"].value_counts().to_dict() for metric in METRICS
        },
        "model_cohorts": scored["model_cohort"].value_counts().to_dict(),
        "covariance_method": scored["covariance_method"].value_counts().to_dict(),
    }
    if synthetic:
        # Normal claims the models have not seen: every flag here is a false alarm.
        unseen = normal_claims(procedures, synthetic, seed=SYNTHETIC_SEED + 1)
        checked = detect_anomalies(unseen, contamination=args.contamination, reference=reference)
        report["metrics_note"] = (
            f"Models fitted on {len(reference)} made-up normal claims, not on real data. "
            "Metrics on the real claims do not measure real-world accuracy."
        )
        report["assumed_contamination"] = args.contamination
        report["synthetic"] = {
            "claims_per_procedure": synthetic,
            "seed": SYNTHETIC_SEED,
            "false_alarm_rate_on_unseen_normal_claims": {
                name: round(float(checked[flag].mean()), 3)
                for name, flag, _ in DETECTORS
                if name != "peer_benchmark"
            },
        }
        reference[["claim_id", "procedure_code", "claimed_amount", "stay_days", "surgery_minutes"]].to_csv(
            args.output_dir / "synthetic_normal_claims.csv", index=False
        )
    if truth is not None:
        report["evaluation"] = evaluate_ground_truth(scored, truth)
    if fitted:
        report["sensitivity"] = sensitivity(claims, truth, args.contamination)
    (args.output_dir / "anomaly_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
