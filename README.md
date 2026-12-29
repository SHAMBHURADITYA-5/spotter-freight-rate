# Freight Rate Prediction

This project predicts the posted rate for truck loads. It trains on January to October 2025 and predicts 12,000 loads from November and December 2025.

## Results

I trained on January to August and tested on September and October.

Expected real-world score (all holdout loads, including broken posted rates):

| Model | Average error (MAE) | RMSE | MAPE |
|---|---|---|---|
| Baseline: median rate by equipment and distance | $135.99 | $638.73 | 6.09% |
| **Final model** | **$87.64** | **$629.02** | **3.86%** |

Normal posted rates only (showing both upper caps, because $4.50 was lowered to $3.75 after seeing the holdout):

| Holdout filter | Rows | Average error (MAE) | RMSE | MAPE |
|---|---|---|---|---|
| Final model ($1.40 to $4.50/mi, original cap) | 9,381 | $32.82 | $104.08 | 1.35% |
| Final model ($1.40 to $3.75/mi, revised cap) | 9,379 | $31.49 | $45.39 | 1.34% |
| Baseline ($1.40 to $3.75/mi) | 9,379 | $80.35 | $111.18 | 3.58% |

About 1.4% of the posted rates are broken, several times too high or too low. If Spotter scores every row including broken rates, expect scores closer to the all-rows table.

## Run it

Spotter's data files are not committed to this repository. Before running, place these files in `data/`:

- `data/train_test.csv`
- `data/validation.csv`
- `data/validation_predictions_template.csv`
- `data/december_chart_inputs.csv` (the filled output is committed here; replace it if re-running from the blank template)

You need Python 3.10 or newer. I used Python 3.13 on a Mac.

```bash
./run.sh
```

The script makes a local `.venv`, installs the packages, trains the model, writes the predictions, runs the scorer, builds the report and runs the tests. After the packages are installed, it takes under a minute.

To run the steps yourself:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python main.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.report
python -m pytest
```

## What's where

| Path | What it is |
|---|---|
| `main.py` | Runs every step in order |
| `src/data.py` | Loads the files, counts problems and cleans the inputs |
| `src/features.py` | Builds the model's features |
| `src/model.py` | The baseline and the final model |
| `src/evaluate.py` | The time-based tests and the checks on `quote_signal` |
| `src/december.py` | Fills in the inputs missing from the December file |
| `src/report.py` | Builds the Word report from `reports/metrics.json` |
| `score.py` | The scorer that came with the assignment |
| `tests/` | Tests for the cleaning, the features and the output files |

## Files to submit

- `validation_predictions.csv`: 12,000 rows of `load_id,predicted_rate`
- `data/december_chart_inputs.csv`: the December file with `predicted_rate` filled in
- `reports/report.docx`: the report, with the December chart inside
- `reports/candidate_december.png`: the chart on its own

## Main choices

- **Test on later dates only.** The real task is to predict the next two months, so every test does the same.
- **Drop `quote_signal`.** It almost copies the answer in some months, flips in others, and is noise in November and December.
- **Drop broken rates from training only.** Every load in `validation.csv` still gets a prediction.
- **Use location, not city names.** Eight cities appear only in the file to predict.
