#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python -m ura_ocr.ocr_box_retention_experiment
