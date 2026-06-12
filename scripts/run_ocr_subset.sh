#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python -m ura_ocr.ocr_experiment --output outputs/day4_ocr_subset.csv --limit 20 --engine paddle_original --config-hash paddle_original_v1 --lang vi --use-angle-cls
