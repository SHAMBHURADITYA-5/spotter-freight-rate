import numpy as np
import pandas as pd
import pytest

from src.data import clean_inputs, has_normal_rate, load
from src.evaluate import HOLDOUT, TUNING_FOLDS, split
from src.features import add_features, quarter_end_push
from src.model import RateModel


@pytest.fixture
def loads():
    return pd.DataFrame({
        "pickup": "Lexington", "delivery": "Fort Wayne",
        "equipment": ["Dry Van", "Reefer", "Flatbed"], "distance": [360.0, 360.0, 360.0],
        "weight": [-30000.0, np.nan, 20000.0],
        "market_index": [1.0, np.nan, 1.2],
        "quote_signal": [2.0, 2.1, 2.2],
        "date": pd.to_datetime(["2025-12-31"] * 3),
        "posted_rate": [800.0, 9000.0, 100.0],
    })


def test_cleaning_fixes_inputs_and_keeps_every_row(loads):
    clean = clean_inputs(loads, default_weight=31000)
    assert clean["weight"].tolist() == [30000, 31000, 20000]
    assert clean["market_index"].tolist() == pytest.approx([1.0, 1.1, 1.2])
    assert "quote_signal" not in clean
    assert len(clean) == 3
    assert loads["weight"].iloc[0] == -30000  # the input is not changed


def test_cleaning_falls_back_to_default_market_index_when_day_is_all_nan(loads):
    single = loads.iloc[[1]].copy()
    clean = clean_inputs(single, default_weight=31000, default_market_index=1.05)
    assert clean["market_index"].iloc[0] == pytest.approx(1.05)


def test_model_predicts_single_row_with_missing_market_index():
    train = load("train_test.csv").sample(2000, random_state=0)
    model = RateModel().fit(train)
    validation = load("validation.csv")
    single_nan = validation[validation["market_index"].isna()].head(1)
    predicted = model.predict(single_nan)
    assert len(predicted) == 1
    assert np.isfinite(predicted[0]) and predicted[0] > 0


def test_broken_rates_are_flagged(loads):
    assert has_normal_rate(loads).tolist() == [True, False, False]


def test_quarter_end_push():
    dates = pd.Series(pd.to_datetime(["2025-10-15", "2025-12-01", "2025-12-15", "2025-12-31"]))
    push = quarter_end_push(dates)
    assert push.iloc[0] == 0
    assert push.is_monotonic_increasing
    assert push.iloc[-1] == 1


def test_features_have_no_gaps(loads):
    x = add_features(clean_inputs(loads, 31000))
    assert not x.isna().any().any()
    assert x["lane"].iloc[0] == "Lexington > Fort Wayne"
    assert x["push_Flatbed"].tolist() == [0, 0, 1]


def test_training_dates_always_come_before_test_dates():
    train = load("train_test.csv")
    for window in [*TUNING_FOLDS, HOLDOUT]:
        past, future = split(train, window)
        assert past["date"].max() < future["date"].min()


def test_model_ignores_quote_signal_and_handles_new_cities():
    train = load("train_test.csv").sample(3000, random_state=0)
    model = RateModel().fit(train)
    validation = load("validation.csv")
    new_city = validation[~validation["pickup"].isin(train["pickup"])].head(50)
    predicted = model.predict(new_city)
    assert (predicted > 0).all()
    np.testing.assert_allclose(predicted, model.predict(new_city.assign(quote_signal=99.0)))
