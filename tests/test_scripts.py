from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_test_scripts_use_project_local_pytest_temp_and_disable_cache():
    powershell_script = (ROOT / "scripts" / "test.ps1").read_text(encoding="utf-8")
    bash_script = (ROOT / "scripts" / "test.sh").read_text(encoding="utf-8")

    for script in [powershell_script, bash_script]:
        assert "--basetemp" in script
        assert "outputs" in script
        assert "pytest-tmp" in script
        assert "no:cacheprovider" in script


def test_test_scripts_use_unique_pytest_temp_directories():
    powershell_script = (ROOT / "scripts" / "test.ps1").read_text(encoding="utf-8")
    bash_script = (ROOT / "scripts" / "test.sh").read_text(encoding="utf-8")

    assert "[guid]::NewGuid" in powershell_script
    assert "pytest-tmp-$$" in bash_script


def test_product_match_experiment_scripts_call_module():
    powershell_script = (ROOT / "scripts" / "run_product_match_experiment.ps1").read_text(encoding="utf-8")
    bash_script = (ROOT / "scripts" / "run_product_match_experiment.sh").read_text(encoding="utf-8")

    assert "ura_ocr.product_match_experiment" in powershell_script
    assert "ura_ocr.product_match_experiment" in bash_script


def test_ocr_box_retention_scripts_call_module():
    powershell_script = (ROOT / "scripts" / "run_ocr_box_retention.ps1").read_text(encoding="utf-8")
    bash_script = (ROOT / "scripts" / "run_ocr_box_retention.sh").read_text(encoding="utf-8")

    assert "ura_ocr.ocr_box_retention_experiment" in powershell_script
    assert "ura_ocr.ocr_box_retention_experiment" in bash_script
