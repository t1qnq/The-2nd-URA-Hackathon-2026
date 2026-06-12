$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"
python -m ura_ocr.evaluate --mode oracle --output outputs/oracle_baseline.csv
