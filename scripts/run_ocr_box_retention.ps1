$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m ura_ocr.ocr_box_retention_experiment
