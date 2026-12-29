"""Load the files, check them for problems, and fix what can be fixed."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Real rates sit between about $1.58 and $3.57 per mile. January to August has no
# rows at all from $1.25 to $1.58 or from $3.57 to $4.32, so these cut points
# fall in the empty gaps between normal rates and broken ones.
MIN_RATE_PER_MILE = 1.4
MAX_RATE_PER_MILE = 3.75


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def quality_report(df: pd.DataFrame) -> dict:
    """Count each data problem. Nothing is changed here."""
    keys = [c for c in df.columns if c != "load_id"]
    cities = pd.concat([
        df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates()
    report = {
        "rows": len(df),
        "duplicate_ids": int(df["load_id"].duplicated().sum()),
        "duplicate_rows": int(df.duplicated(keys).sum()),
        "missing_weight": int(df["weight"].isna().sum()),
        "negative_weight": int((df["weight"] < 0).sum()),
        "missing_market_index": int(df["market_index"].isna().sum()),
        "non_positive_distance": int((df["distance"] <= 0).sum()),
        "same_pickup_and_delivery": int((df["pickup"] == df["delivery"]).sum()),
        "cities": int(cities["city"].nunique()),
        "cities_with_conflicting_coordinates": int(cities["city"].duplicated().sum()),
    }
    if "posted_rate" in df:
        report["broken_rate"] = int((~has_normal_rate(df)).sum())
    return report


def has_normal_rate(df: pd.DataFrame) -> pd.Series:
    """True where the posted rate per mile is believable."""
    rate_per_mile = df["posted_rate"] / df["distance"]
    return rate_per_mile.between(MIN_RATE_PER_MILE, MAX_RATE_PER_MILE)


def clean_inputs(
    df: pd.DataFrame, default_weight: float, default_market_index: float | None = None
) -> pd.DataFrame:
    """Fix the input columns. Safe for unlabelled data; never drops a row."""
    out = df.copy()
    # Negative weights have the same sizes as normal ones: the sign is wrong.
    out["weight"] = out["weight"].abs().fillna(default_weight)
    # The market index is nearly the same for every load on a given day.
    same_day = out.groupby("date")["market_index"].transform("mean")
    if default_market_index is not None:
        same_day = same_day.fillna(default_market_index)
    out["market_index"] = out["market_index"].fillna(same_day)
    # Unreliable column: see quote_signal_check() in evaluate.py.
    return out.drop(columns="quote_signal", errors="ignore")
