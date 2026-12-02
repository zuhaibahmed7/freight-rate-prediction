#!/usr/bin/env bash
# Reproduce everything: validation experiments -> figures -> final predictions -> official scorer.
set -euo pipefail
python -m src.validate            # ~3-5 min on 1 CPU; writes outputs/*.csv
python -m src.make_figures        # writes report/figures/*.png
python -m src.make_submission     # writes validation_predictions.csv + data/december_chart_inputs_predicted.csv
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs_predicted.csv
