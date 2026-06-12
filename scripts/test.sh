#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python scripts/validate_setup.py
python -m pytest tests -q
