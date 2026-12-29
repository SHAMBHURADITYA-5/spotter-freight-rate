#!/usr/bin/env bash
# One command to reproduce everything: ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt

.venv/bin/python main.py
.venv/bin/python score.py --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
.venv/bin/python -m src.report
.venv/bin/python -m pytest -q
