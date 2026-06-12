#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
pytest_temp="outputs/pytest-tmp-$$"

python scripts/validate_setup.py
python -m pytest tests -q --basetemp "$pytest_temp" -p no:cacheprovider
