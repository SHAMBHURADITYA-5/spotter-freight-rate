"""Turn cleaned loads into model features."""

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
QUARTER_END_DAYS = 42  # rates start to climb about six weeks before quarter end


def quarter_end_push(date: pd.Series) -> pd.Series:
    """0 for most of the quarter, then a smooth climb to 1 on its last day."""
    quarter_end = date.dt.to_period("Q").dt.end_time.dt.normalize()
    days_left = (quarter_end - date).dt.days
    return (1 - days_left / QUARTER_END_DAYS).clip(lower=0) ** 2


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_distance"] = np.log(out["distance"])
    out["market_x_distance"] = out["market_index"] * out["log_distance"]
    out["years"] = (out["date"] - START).dt.days / 365
    push = quarter_end_push(out["date"])
    for equipment in ("Dry Van", "Reefer", "Flatbed"):
        flag = (out["equipment"] == equipment).astype(float)
        out[f"is_{equipment}"] = flag
        out[f"push_{equipment}"] = push * flag  # Flatbed climbs the most
    out["lane"] = out["pickup"] + " > " + out["delivery"]
    return out
