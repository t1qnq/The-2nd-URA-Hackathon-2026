$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"
python scripts\validate_setup.py
python -m pytest tests -q
