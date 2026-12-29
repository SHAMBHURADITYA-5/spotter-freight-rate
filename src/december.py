"""Build full model inputs for the fixed December lane, where only the date changes."""

import pandas as pd


def build_inputs(december, train, validation) -> pd.DataFrame:
    """Add the columns the December file does not have.

    Coordinates: each city has one fixed point in the data, so look it up.
    Market index: validation.csv lists it for about 200 real loads on every
    December day, so use that day's average instead of guessing a forecast.
    """
    out = december.drop(columns="predicted_rate", errors="ignore").copy()
    loads = pd.concat([train, validation])
    for side in ("pickup", "delivery"):
        points = loads.drop_duplicates(side).set_index(side)
        for axis in ("lat", "lon"):
            out[f"{side}_{axis}"] = out[side].map(points[f"{side}_{axis}"])
    out["market_index"] = out["date"].map(validation.groupby("date")["market_index"].mean())
    if out.isna().any().any():
        raise ValueError("December inputs still have missing values")
    return out
