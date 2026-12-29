"""Time-aware testing: always train on the past and test on the next two months."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from src.data import has_normal_rate
from src.model import COORDS, BaselineModel, RateModel

# Used to choose the model.
TUNING_FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01")]
# Used only for the final score.
HOLDOUT = ("2025-09-01", "2025-11-01")

CANDIDATES = {
    "Baseline (median by equipment and distance)": BaselineModel,
    "Linear only": lambda: RateModel(use_trees=False),
    "Final model without date trend": lambda: RateModel(use_trend=False),
    "Final model without quarter-end effect": lambda: RateModel(use_quarter_end=False),
    "Final model trained with broken rates left in": lambda: RateModel(drop_broken=False),
    "Final model (linear + boosted trees)": RateModel,
}
FINAL = "Final model (linear + boosted trees)"
BASELINE = "Baseline (median by equipment and distance)"


def split(df, window):
    start, end = map(pd.Timestamp, window)
    return df[df["date"] < start], df[(df["date"] >= start) & (df["date"] < end)]


def metrics(actual, predicted) -> dict:
    error = np.asarray(predicted) - np.asarray(actual)
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "MAPE": float(np.abs(error / np.asarray(actual)).mean() * 100),
        "bias_pct": float(error.sum() / np.sum(actual) * 100),
    }


def score(test, predicted) -> dict:
    """Score every row, and again on rows whose posted rate is not broken."""
    good = has_normal_rate(test).to_numpy()
    return {
        "all_rows": metrics(test["posted_rate"], predicted),
        "normal_rows": metrics(test["posted_rate"][good], predicted[good]),
    }


def tuning_table(train) -> dict:
    results = {name: [] for name in CANDIDATES}
    for window in TUNING_FOLDS:
        past, future = split(train, window)
        for name, make in CANDIDATES.items():
            results[name].append(score(future, make().fit(past).predict(future)))
    return {
        name: {part: {m: float(np.mean([f[part][m] for f in folds])) for m in folds[0][part]}
               for part in ("all_rows", "normal_rows")}
        for name, folds in results.items()
    }


def holdout_results(train):
    past, future = split(train, HOLDOUT)
    model = RateModel().fit(past)
    predicted = model.predict(future)
    scores = {
        BASELINE: score(future, BaselineModel().fit(past).predict(future)),
        FINAL: score(future, predicted),
    }
    return scores, feature_importance(model, future), future.assign(predicted=predicted)


def holdout_cap_comparison(scored) -> dict:
    """Score holdout predictions at the original $4.50 cap, the revised $3.75 cap, and on all rows."""
    rpm = scored["posted_rate"] / scored["distance"]
    masks = {
        "cap_450": rpm.between(1.4, 4.5).to_numpy(),
        "cap_375": rpm.between(1.4, 3.75).to_numpy(),
        "all_rows": np.ones(len(scored), dtype=bool),
    }
    return {
        label: {"n": int(mask.sum()), **metrics(scored["posted_rate"][mask], scored["predicted"][mask])}
        for label, mask in masks.items()
    }


def trend_slope_check(train) -> dict:
    """Compare the scaled Ridge coefficient on years for Jan-Aug vs Jan-Oct."""
    def slope(df):
        m = RateModel().fit(df)
        ct = m.linear_.named_steps["columntransformer"]
        ridge = m.linear_.named_steps["ridge"]
        idx = ct.transformers_[0][2].index("years")
        return float(ridge.coef_[idx])

    past, _ = split(train, HOLDOUT)
    jan_aug, jan_oct = slope(past), slope(train)
    return {"jan_aug": jan_aug, "jan_oct": jan_oct, "pct_change": float((jan_oct / jan_aug - 1) * 100)}


def weekly_rates(scored) -> dict:
    """Average rate per mile by week on the holdout: actual next to predicted."""
    good = scored[has_normal_rate(scored)]
    by_week = good.groupby(good["date"].dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d"))
    miles = by_week["distance"].sum()
    return {
        "actual": (by_week["posted_rate"].sum() / miles).round(4).to_dict(),
        "predicted": (by_week["predicted"].sum() / miles).round(4).to_dict(),
    }


def feature_importance(model, test) -> dict:
    """Shuffle one group of columns at a time and see how much MAE gets worse."""
    test = test[has_normal_rate(test)]
    x = model._prepare(test)
    groups = {
        "Distance": ["distance", "log_distance"],
        "Equipment": [c for c in x if c.startswith("is_")],
        "Location (pickup, delivery, lane)": [*COORDS, "lane"],
        "Weight": ["weight"],
        "Market index": ["market_index"],
        "Date (trend and quarter end)": ["years", "push"],
    }
    push = x[["push_Dry Van", "push_Reefer", "push_Flatbed"]].sum(axis=1)
    base = metrics(test["posted_rate"], model.predict_features(x))["MAE"]
    order = np.random.default_rng(0).permutation(len(x))
    result = {}
    for name, columns in groups.items():
        shuffled = x.assign(push=push)
        shuffled[columns] = shuffled[columns].to_numpy()[order]
        for equipment in ("Dry Van", "Reefer", "Flatbed"):
            shuffled[f"push_{equipment}"] = shuffled["push"] * shuffled[f"is_{equipment}"]
        shuffled["market_x_distance"] = shuffled["market_index"] * shuffled["log_distance"]
        result[name] = metrics(test["posted_rate"], model.predict_features(shuffled))["MAE"] - base
    return dict(sorted(result.items(), key=lambda item: -item[1]))


def new_city_check(train, n_cities=8) -> dict:
    """Hide some cities from training, then score only loads that touch them."""
    past, future = split(train, HOLDOUT)
    names = np.sort(train["pickup"].unique())
    hidden = np.random.default_rng(0).choice(names, n_cities, replace=False)

    def touches(df):
        return df["pickup"].isin(hidden) | df["delivery"].isin(hidden)

    test = future[touches(future)]
    return {
        "loads": len(test),
        "cities_hidden": score(test, RateModel().fit(past[~touches(past)]).predict(test))["normal_rows"],
        "cities_known": score(test, RateModel().fit(past).predict(test))["normal_rows"],
    }


def quote_signal_check(train, validation) -> dict:
    """Show that quote_signal cannot be trusted."""
    good = train[has_normal_rate(train)]
    good = good.assign(rate_per_mile=good["posted_rate"] / good["distance"])
    month = good["date"].dt.strftime("%Y-%m")
    with_rate = {m: float(g["quote_signal"].corr(g["rate_per_mile"])) for m, g in good.groupby(month)}
    # No labels needed: a real rate signal must move with distance.
    both = pd.concat([good, validation])
    month = both["date"].dt.strftime("%Y-%m")
    with_distance = {
        m: float(g["quote_signal"].corr(np.log(g["distance"]))) for m, g in both.groupby(month)
    }

    # How a random split hides the problem.
    columns = ["quote_signal", "distance", "weight", "market_index", *COORDS]

    def test_mae(past, future):
        past, future = past[has_normal_rate(past)], future[has_normal_rate(future)]
        def x(df):
            return df[columns].assign(day=df["date"].dt.dayofyear)
        trees = HistGradientBoostingRegressor(random_state=0)
        trees.fit(x(past), past["posted_rate"] / past["distance"])
        return metrics(future["posted_rate"], trees.predict(x(future)) * future["distance"])["MAE"]

    time_splits = {
        "May-Jun": test_mae(*split(train, TUNING_FOLDS[0])),
        "Jul-Aug": test_mae(*split(train, TUNING_FOLDS[1])),
        "Sep-Oct": test_mae(*split(train, HOLDOUT)),
    }
    return {
        "correlation_with_rate_per_mile": with_rate,
        "correlation_with_log_distance": with_distance,
        "random_split_MAE": test_mae(*train_test_split(train, test_size=0.2, random_state=0)),
        "time_split_MAE": time_splits["Jul-Aug"],
        "time_split_MAEs": time_splits,
    }
