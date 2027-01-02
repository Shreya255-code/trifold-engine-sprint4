"""Synthetic normal claims, used to fit the models when real claims are too few.

These are made up. They scatter around each package's reference values by the
assumed amounts below, so results show how far a claim is from that assumption,
not from real hospital behaviour.
"""

import numpy as np
import pandas as pd

from .features import engineer_features

SEED = 7
AMOUNT_SPREAD = 0.05  # log-normal sigma around the package rate
DURATION_SPREAD = 0.12  # log-normal sigma around the expected surgery time
STAY_OFFSETS = (-1, 0, 1, 2)  # days from the expected stay
STAY_WEIGHTS = (0.15, 0.50, 0.25, 0.10)


def normal_claims(procedures: pd.DataFrame, per_procedure: int, seed: int = SEED) -> pd.DataFrame:
    """Generate normal claims for every procedure; all four reference values are required."""
    values = ["package_rate", "package_ceiling", "expected_stay_days", "expected_duration_minutes"]
    incomplete = procedures.loc[procedures[values].isna().any(axis=1), "procedure_code"]
    if len(incomplete):
        raise ValueError(f"Synthetic claims need every reference value; blank for: {', '.join(incomplete)}")
    rng = np.random.default_rng(seed)
    claims = procedures.loc[procedures.index.repeat(per_procedure)].reset_index(drop=True)
    size = len(claims)
    claims["claim_id"] = [f"SYN-{seed}-{i:05d}" for i in range(size)]
    claims["admission_type"] = "ELECTIVE"
    claims["district"] = claims["state"] = "synthetic"
    claims["claimed_amount"] = (claims["package_rate"] * rng.lognormal(0, AMOUNT_SPREAD, size)).round()
    claims["stay_days"] = (
        claims["expected_stay_days"] + rng.choice(STAY_OFFSETS, size, p=STAY_WEIGHTS)
    ).clip(lower=0)
    claims["surgery_minutes"] = (
        claims["expected_duration_minutes"] * rng.lognormal(0, DURATION_SPREAD, size)
    ).round()
    return engineer_features(claims)
