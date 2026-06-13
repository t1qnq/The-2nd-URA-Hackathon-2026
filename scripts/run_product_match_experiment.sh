#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
python -m ura_ocr.product_match_experiment
