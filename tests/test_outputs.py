"""Check the files we hand in. Run main.py first."""

import pandas as pd

from src.data import DATA, ROOT


def test_validation_predictions():
    out = pd.read_csv(ROOT / "validation_predictions.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    assert list(out.columns) == ["load_id", "predicted_rate"]
    assert len(out) == 12_000
    assert out["load_id"].tolist() == template["load_id"].tolist()
    assert (out["predicted_rate"] > 0).all()


def test_predicted_rates_per_mile_are_believable():
    out = pd.read_csv(ROOT / "validation_predictions.csv")
    miles = pd.read_csv(DATA / "validation.csv")["distance"]
    assert (out["predicted_rate"] / miles).between(1.4, 4.0).all()


def test_december_file():
    december = pd.read_csv(DATA / "december_chart_inputs.csv")
    assert list(december.columns) == [
        "pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert december["date"].tolist() == [f"2025-12-{day:02d}" for day in range(1, 32)]
    assert (december["predicted_rate"] > 0).all()
    assert december.drop(columns=["date", "predicted_rate"]).drop_duplicates().shape[0] == 1
