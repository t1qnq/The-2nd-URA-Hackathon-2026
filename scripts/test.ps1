$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"
$pytestTemp = Join-Path (Get-Location) "outputs\pytest-tmp"
New-Item -ItemType Directory -Force -Path $pytestTemp | Out-Null

python scripts\validate_setup.py
python -m pytest tests -q --basetemp $pytestTemp -p no:cacheprovider
