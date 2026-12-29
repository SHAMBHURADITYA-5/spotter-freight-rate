"""Baseline and final model. Both predict rate per mile, then multiply by miles."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler,
)

from src.data import clean_inputs, has_normal_rate
from src.features import add_features

EQUIPMENT = ["is_Dry Van", "is_Reefer", "is_Flatbed"]
PUSH = ["push_Dry Van", "push_Reefer", "push_Flatbed"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
# No date columns here: trees cannot continue a trend past the training dates.
TREE_FEATURES = ["log_distance", "weight", "market_index", *EQUIPMENT, *COORDS]


class BaselineModel:
    """Median rate per mile for each equipment type and distance band."""

    BANDS = [0, 150, 250, 350, 500, 750, 1000, 1500, 2000, np.inf]

    def _keys(self, df):
        band = pd.cut(df["distance"], self.BANDS, labels=False)
        return pd.MultiIndex.from_arrays([df["equipment"], band])

    def fit(self, df):
        good = df[has_normal_rate(df)]
        rate = good["posted_rate"] / good["distance"]
        self.table_ = rate.groupby(self._keys(good)).median()
        self.default_ = rate.median()
        return self

    def predict(self, df):
        rate = self.table_.reindex(self._keys(df)).fillna(self.default_).to_numpy()
        return rate * df["distance"].to_numpy()


def _half(x):
    """Shrink lane flags so a lane with few loads moves the price only a little."""
    return x * 0.5


def _linear_part(use_trend, use_quarter_end):
    numbers = ["market_index", "market_x_distance"]
    numbers += ["years"] if use_trend else []
    numbers += PUSH if use_quarter_end else []

    def location_map():
        return make_pipeline(StandardScaler(), Nystroem(gamma=0.5, n_components=40, random_state=0))

    lane = make_pipeline(OneHotEncoder(handle_unknown="ignore"), FunctionTransformer(_half))
    return make_pipeline(
        ColumnTransformer([
            ("numbers", StandardScaler(), numbers),
            ("equipment", "passthrough", EQUIPMENT),
            ("distance", SplineTransformer(n_knots=8), ["log_distance"]),
            ("weight", SplineTransformer(n_knots=10), ["weight"]),
            ("pickup_map", location_map(), COORDS[:2]),
            ("delivery_map", location_map(), COORDS[2:]),
            ("lane", lane, ["lane"]),
        ], sparse_threshold=1),
        Ridge(alpha=1.0),
    )


class RateModel:
    """Step 1: a linear model learns the main shape, including the date trend.
    Step 2: small boosted trees learn whatever the linear model missed.
    """

    def __init__(self, use_trend=True, use_quarter_end=True, use_trees=True, drop_broken=True):
        self.use_trend = use_trend
        self.use_quarter_end = use_quarter_end
        self.use_trees = use_trees
        self.drop_broken = drop_broken

    def _prepare(self, df):
        return add_features(clean_inputs(df, self.default_weight_, self.default_market_index_))

    def fit(self, df):
        if self.drop_broken:
            df = df[has_normal_rate(df)]
        self.default_weight_ = float(df["weight"].abs().median())
        self.default_market_index_ = float(df["market_index"].median())
        x = self._prepare(df)
        y = np.log(x["posted_rate"] / x["distance"])
        self.linear_ = _linear_part(self.use_trend, self.use_quarter_end).fit(x, y)
        if self.use_trees:
            self.trees_ = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=40, l2_regularization=1.0, random_state=0,
            ).fit(x[TREE_FEATURES], y - self.linear_.predict(x))
        return self

    def predict(self, df):
        return self.predict_features(self._prepare(df))

    def predict_features(self, x):
        log_rate = self.linear_.predict(x)
        if self.use_trees:
            log_rate = log_rate + self.trees_.predict(x[TREE_FEATURES])
        return np.exp(log_rate) * x["distance"].to_numpy()
