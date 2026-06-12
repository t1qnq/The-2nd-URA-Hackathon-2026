#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python -m ura_ocr.candidate_experiment --output outputs/day3_candidates.csv
