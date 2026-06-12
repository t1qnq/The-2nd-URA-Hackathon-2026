#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
mkdir -p outputs/pytest-tmp

python scripts/validate_setup.py
python -m pytest tests -q --basetemp outputs/pytest-tmp -p no:cacheprovider
