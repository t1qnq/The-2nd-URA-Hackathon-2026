$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"
$pytestTemp = Join-Path (Get-Location) ("outputs\pytest-tmp-" + [guid]::NewGuid().ToString("N"))

python scripts\validate_setup.py
python -m pytest tests -q --basetemp $pytestTemp -p no:cacheprovider
