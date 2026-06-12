$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m ura_ocr.ocr_postprocess_experiment
