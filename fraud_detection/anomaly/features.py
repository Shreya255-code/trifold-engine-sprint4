"""Claim features and peer benchmarks."""

from pathlib import Path

import numpy as np
import pandas as pd

MIN_PEERS = 5
Z_LIMIT = 3.0
# metric -> smallest spread allowed, so near-identical peers cannot inflate z-scores
METRICS = {
    "claimed_amount": lambda centre: 0.10 * centre,
    "stay_days": lambda centre: 1.0,
    "surgery_minutes": lambda centre: 0.10 * centre,
}
FEATURES = ["amount_log_ratio", "excess_stay_days", "duration_log_ratio"]
MISSING_FLAGS = ["amount_missing", "stay_missing", "duration_missing"]
REQUIRED_COLUMNS = {
    "claims": {
        "claim_id", "procedure_code", "hospital_id", "admission_type", "package_amount_claimed",
        "admission_time", "discharge_time", "surgery_start_time", "surgery_end_time",
    },
    "procedures": {
        "procedure_code", "package_rate", "package_ceiling",
        "expected_stay_days", "expected_duration_minutes",
    },
    "hospitals": {"hospital_id", "district", "state"},
}


def _read(data_dir: str | Path, name: str, key: str) -> pd.DataFrame:
    """Read one table and check its columns and primary key."""
    path = Path(data_dir) / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    table = pd.read_csv(path, encoding="utf-8-sig")
    absent = REQUIRED_COLUMNS[name] - set(table.columns)
    if absent:
        raise ValueError(f"{name}.csv is missing columns: {', '.join(sorted(absent))}")
    if table.empty:
        raise ValueError(f"{name}.csv has no rows")
    for column in table.columns.intersection(["claim_id", "procedure_code", "hospital_id"]):
        table[column] = table[column].astype("string").str.strip().replace("", pd.NA)
    if table[key].isna().any():
        raise ValueError(f"{name}.csv has blank {key} values")
    repeated = sorted(table.loc[table[key].duplicated(), key].unique())
    if repeated:
        raise ValueError(f"{name}.csv has duplicate {key}: {', '.join(repeated)}")
    return table


def load_claims(data_dir: str | Path) -> pd.DataFrame:
    """Validate the tables, join them and derive the features."""
    claims = _read(data_dir, "claims", "claim_id")
    procedures = _read(data_dir, "procedures", "procedure_code")
    hospitals = _read(data_dir, "hospitals", "hospital_id")
    for column, table in (("procedure_code", procedures), ("hospital_id", hospitals)):
        unmatched = claims.loc[~claims[column].isin(table[column]), "claim_id"]
        if len(unmatched):
            raise ValueError(f"Claims with unknown or blank {column}: {', '.join(unmatched)}")

    # Columns that come from the other tables must not already be in claims.
    joined = set(procedures.columns) - {"procedure_code"} | {"district", "state"}
    claims = claims.drop(columns=claims.columns.intersection(list(joined)))
    for column in ("district", "state"):
        hospitals[column] = hospitals[column].astype("string").str.strip().str.title().astype(object)

    claims = claims.merge(
        procedures, on="procedure_code", how="left", validate="many_to_one"
    ).merge(
        hospitals[["hospital_id", "district", "state"]],
        on="hospital_id",
        how="left",
        validate="many_to_one",
    )

    def days(start: str, end: str) -> pd.Series:
        parsed = [
            pd.to_datetime(claims[column], errors="coerce", utc=True, format="ISO8601")
            for column in (start, end)
        ]
        return (parsed[1] - parsed[0]).dt.total_seconds() / 86400

    claims["claimed_amount"] = claims["package_amount_claimed"].astype("string").str.replace(",", "")
    claims["stay_days"] = days("admission_time", "discharge_time")
    claims["surgery_minutes"] = days("surgery_start_time", "surgery_end_time") * 1440
    return engineer_features(claims)


def engineer_features(claims: pd.DataFrame) -> pd.DataFrame:
    """Derive model features. Unusable inputs become NaN and are marked, never zeroed."""
    claims = claims.copy()
    for column in (*METRICS, "package_rate", "package_ceiling",
                   "expected_stay_days", "expected_duration_minutes"):
        # Plain floats: nullable types raise on comparisons with missing values.
        claims[column] = pd.to_numeric(claims[column], errors="coerce").astype(float).replace(
            [np.inf, -np.inf], np.nan
        )
    for column in ("claimed_amount", "surgery_minutes", "package_rate", "package_ceiling",
                   "expected_duration_minutes"):
        claims[column] = claims[column].where(claims[column] > 0)
    for column in ("stay_days", "expected_stay_days"):
        claims[column] = claims[column].where(claims[column] >= 0)

    # Clipped at zero: billing below the package rate or a shorter stay is not suspicious.
    claims["amount_log_ratio"] = np.log(claims["claimed_amount"] / claims["package_rate"]).clip(lower=0)
    claims["excess_stay_days"] = (claims["stay_days"] - claims["expected_stay_days"]).clip(lower=0)
    claims["duration_log_ratio"] = np.log(
        claims["surgery_minutes"] / claims["expected_duration_minutes"]
    )

    # Extreme inputs can still overflow a ratio.
    claims[FEATURES] = claims[FEATURES].replace([np.inf, -np.inf], np.nan)

    claims["amount_missing"] = claims["amount_log_ratio"].isna()
    claims["stay_missing"] = claims["excess_stay_days"].isna()
    # Day-care procedures (e.g. dialysis) have no operation to time.
    claims["duration_missing"] = claims["duration_log_ratio"].isna() & claims["admission_type"].astype("string").str.strip().str.upper().ne("DAY_CARE").fillna(True).astype(bool)
    return claims


def add_peer_deviations(claims: pd.DataFrame) -> pd.DataFrame:
    """Compare each claim with other claims for the same package.

    Each metric uses the district if it has MIN_PEERS valid values, else the
    state. Failing both, its level stays "catalogue": only the package-rate
    features apply. Two deviations are reported: ``_sd_z`` (mean and standard
    deviation) and ``_robust_z`` (median and 1.4826 * MAD).
    """
    claims = claims.copy()
    package_column = "package_code" if "package_code" in claims.columns else "procedure_code"
    for metric in METRICS:
        claims[f"{metric}_level"] = "catalogue"
        claims[f"{metric}_peers"] = 0
        for suffix in ("median", "mean", "sd_z", "robust_z"):
            claims[f"{metric}_{suffix}"] = np.nan

    for index, claim in claims.iterrows():
        package = claims[
            (claims[package_column] == claim[package_column]) & (claims.index != index)
        ]
        for metric, floor in METRICS.items():
            if pd.isna(claim[metric]):
                continue
            for level in ("district", "state"):
                values = package.loc[package[level] == claim[level], metric].dropna()
                if len(values) >= MIN_PEERS:
                    break
            else:
                continue

            median, mean = values.median(), values.mean()
            mad = 1.4826 * (values - median).abs().median()
            claims.loc[index, [f"{metric}_level", f"{metric}_peers"]] = level, len(values)
            claims.loc[index, f"{metric}_median"] = median
            claims.loc[index, f"{metric}_mean"] = mean
            claims.loc[index, f"{metric}_robust_z"] = (claim[metric] - median) / max(mad, floor(median))
            claims.loc[index, f"{metric}_sd_z"] = (claim[metric] - mean) / max(values.std(), floor(mean))
    return claims
