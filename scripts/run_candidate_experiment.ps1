$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"
python -m ura_ocr.candidate_experiment --output outputs/day3_candidates.csv
