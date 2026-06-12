#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python -m ura_ocr.evaluate --mode oracle --output outputs/oracle_baseline.csv
