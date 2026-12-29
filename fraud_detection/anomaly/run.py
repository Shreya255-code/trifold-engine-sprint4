"""Score a claims dataset and evaluate the detector."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .detector import detect_anomalies, to_findings
from .features import load_claims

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


def metrics(actual: pd.Series, scored: pd.DataFrame) -> dict:
    report = {"claims": len(scored), "positives": int(actual.sum())}
    for name, column in (
        ("isolation_forest", "forest_flag"),
        ("robust_covariance", "covariance_flag"),
        ("peer_benchmark", "benchmark_flag"),
        ("final", "is_anomaly"),
    ):
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, scored[column], average="binary", zero_division=0
        )
        report[name] = {
            "flagged": int(scored[column].sum()),
            "precision": round(float(precision), 3),
            "recall": round(float(recall), 3),
            "f1": round(float(f1), 3),
        }
    both_classes = actual.nunique() == 2
    for name, function in (("pr_auc", average_precision_score), ("roc_auc", roc_auc_score)):
        report[name] = round(float(function(actual, scored["anomaly_score"])), 3) if both_classes else None
    return report


def evaluate_ground_truth(scored: pd.DataFrame, truth: pd.DataFrame) -> dict:
    unlabelled = set(scored["claim_id"]) ^ set(truth["claim_id"])
    unknown = set(truth["scenario"]) - STATISTICAL_SCENARIOS - OTHER_SCENARIOS
    if unlabelled or unknown:
        raise ValueError(f"Ground truth incomplete: claims {sorted(unlabelled)}, scenarios {sorted(unknown)}")
    merged = scored.merge(truth, on="claim_id", validate="one_to_one")
    return metrics(merged["scenario"].isin(STATISTICAL_SCENARIOS), merged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "processed",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scored = detect_anomalies(load_claims(args.data_dir))

    columns = ["claim_id", "procedure_code", "district", "claimed_amount", "stay_days",
               "surgery_minutes", "benchmark_level", "peer_count"]
    columns += [c for c in scored.columns if c.endswith(("_sd_z", "_robust_z", "_missing", "_flag"))]
    columns += ["forest_score", "mahalanobis_sq", "anomaly_score", "is_anomaly",
                "risk_category", "detected_by", "reason"]
    scored[columns].sort_values("anomaly_score", ascending=False).round(3).to_csv(
        args.output_dir / "anomaly_scores.csv", index=False
    )
    findings = to_findings(scored)
    (args.output_dir / "anomaly_findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    for finding in findings:
        print(f"{finding['case_number']} {finding['explanation']}")

    report = {"benchmark_coverage": scored["benchmark_level"].value_counts().to_dict()}
    truth_path = args.data_dir / "ground_truth.csv"
    if truth_path.exists():
        report["evaluation"] = evaluate_ground_truth(scored, pd.read_csv(truth_path, encoding="utf-8-sig"))
    (args.output_dir / "anomaly_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
