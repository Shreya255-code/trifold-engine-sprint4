"""Score a claims dataset and evaluate the detector."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .detector import CONTAMINATION, MIN_CLAIMS, detect_anomalies, to_findings
from .extract import REFERENCE_DIR, extract_dataset
from .features import METRICS, load_claims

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
        default=CONTAMINATION,
        help="assumed share of anomalous claims, sets the Isolation Forest threshold (default: %(default)s)",
    )
    parser.add_argument(
        "--procedures",
        type=Path,
        help="package reference table to use with document folders (default: reference/procedures.csv)",
    )
    args = parser.parse_args()
    if not 0 < args.contamination < 0.5:
        parser.error("--contamination must be between 0 and 0.5")
    try:
        data_dir, truth_path = args.data_dir, args.data_dir / "ground_truth.csv"
        if not (data_dir / "claims.csv").is_file():
            data_dir = extract_dataset(args.data_dir, args.output_dir / "tables", args.procedures)
            if not truth_path.is_file():
                truth_path = REFERENCE_DIR / "ground_truth.csv"
        claims = load_claims(data_dir)
        scored = detect_anomalies(claims, contamination=args.contamination)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    columns = ["claim_id", "procedure_code", "district", "claimed_amount", "stay_days",
               "surgery_minutes", "model_cohort",
               "covariance_method", "needs_review"]
    columns += [c for c in scored.columns if c.endswith(("_level", "_peers", "_sd_z", "_robust_z", "_missing", "_flag"))]
    columns += ["forest_score", "forest_threshold", "mahalanobis_sq", "benchmark_z",
                "anomaly_score", "is_anomaly", "risk_category", "detected_by", "reason"]
    scored[columns].sort_values("anomaly_score", ascending=False).round(3).to_csv(
        args.output_dir / "anomaly_scores.csv", index=False
    )
    findings = to_findings(scored)
    (args.output_dir / "anomaly_findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    for finding in findings:
        print(f"{finding['case_number']} {finding['explanation']}")

    fitted = len(claims) >= MIN_CLAIMS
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
    if truth is not None:
        report["evaluation"] = evaluate_ground_truth(scored, truth)
    if fitted:
        report["sensitivity"] = sensitivity(claims, truth, args.contamination)
    (args.output_dir / "anomaly_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
