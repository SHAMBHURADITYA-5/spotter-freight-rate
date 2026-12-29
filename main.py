"""Run the whole project: check data, test models, train, predict, and write results."""

import json

import numpy as np

from src import evaluate
from src.data import DATA, ROOT, load, quality_report
from src.december import build_inputs
from src.model import RateModel

REPORTS = ROOT / "reports"


def main():
    train, validation = load("train_test.csv"), load("validation.csv")
    december = load("december_chart_inputs.csv")

    print("1/5 Checking data")
    results = {"quality": {"train": quality_report(train), "validation": quality_report(validation)}}
    new = set(validation["pickup"]) | set(validation["delivery"])
    new -= set(train["pickup"]) | set(train["delivery"])
    results["quality"]["new_cities"] = sorted(new)
    results["quality"]["loads_with_new_city"] = int(
        (validation["pickup"].isin(new) | validation["delivery"].isin(new)).sum())
    results["quote_signal"] = evaluate.quote_signal_check(train, validation)

    print("2/5 Comparing models on May-Jun and Jul-Aug")
    results["tuning"] = evaluate.tuning_table(train)

    print("3/5 Final test on Sep-Oct")
    results["holdout"], results["importance"], scored = evaluate.holdout_results(train)
    results["holdout_cap_comparison"] = evaluate.holdout_cap_comparison(scored)
    results["trend_slope"] = evaluate.trend_slope_check(train)
    results["holdout_weekly"] = evaluate.weekly_rates(scored)
    results["new_cities"] = evaluate.new_city_check(train)
    for name, parts in results["holdout"].items():
        for part, m in parts.items():
            print(f"  {name} | {part}: MAE ${m['MAE']:.2f}  RMSE ${m['RMSE']:.2f}  MAPE {m['MAPE']:.2f}%")

    print("4/5 Training on all labelled data and predicting")
    model = RateModel().fit(train)
    predictions = validation[["load_id"]].assign(predicted_rate=model.predict(validation).round(2))
    predictions.to_csv(ROOT / "validation_predictions.csv", index=False)

    inputs = build_inputs(december, train, validation)
    december["predicted_rate"] = model.predict(inputs).round(2)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)
    results["december"] = {
        "market_index": dict(zip(december["date"].dt.strftime("%Y-%m-%d"), inputs["market_index"].round(4))),
        "predicted_rate": dict(zip(december["date"].dt.strftime("%Y-%m-%d"), december["predicted_rate"])),
    }

    print("5/5 Saving metrics")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    assert np.isfinite(predictions["predicted_rate"]).all()


if __name__ == "__main__":
    main()
