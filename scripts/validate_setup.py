"""Validate the lightweight project setup for Codex sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "AGENTS.md",
    "README.md",
    "docs/PROJECT_CONTEXT.md",
    "docs/PRD.md",
    "docs/ROADMAP.md",
    "docs/CURRENT_STATE.md",
    "docs/ARCHITECTURE.md",
    "docs/RUNBOOK.md",
    "docs/DECISIONS.md",
    "docs/TASKS.md",
    "docs/URA_KAGGLE_VALIDATION_PLAYBOOK.md",
    "docs/superpowers/plans/2026-06-12-ura-kaggle-pipeline-implementation-plan.md",
    "docs/superpowers/plans/2026-06-12-kaggle-smoke-runner.md",
    "docs/superpowers/plans/2026-06-13-day5-1-exact-match-specificity-plan.md",
    "docs/superpowers/plans/2026-06-13-day5-2-ocr-box-artifacts-plan.md",
    "docs/superpowers/plans/2026-06-13-day5-3-whole-box-ocr-cap-plan.md",
    "docs/superpowers/plans/2026-06-15-day5-3-reliability-remediation-plan.md",
    "docs/superpowers/specs/2026-06-13-day5-1-exact-match-specificity-design.md",
    "docs/superpowers/specs/2026-06-13-day5-2-ocr-box-artifacts-design.md",
    "docs/superpowers/specs/2026-06-13-day5-3-whole-box-ocr-cap-design.md",
    "docs/superpowers/specs/2026-06-15-day5-3-reliability-remediation-design.md",
    "requirements.txt",
    ".env.example",
    ".gitignore",
    "kaggle_kernel/kernel-metadata.json",
    "kaggle_kernel/run_ura_pipeline.py",
    "src/ura_ocr/__init__.py",
    "src/ura_ocr/paths.py",
    "src/ura_ocr/data.py",
    "src/ura_ocr/metrics.py",
    "src/ura_ocr/submission.py",
    "src/ura_ocr/day1_check.py",
    "src/ura_ocr/text.py",
    "src/ura_ocr/catalog.py",
    "src/ura_ocr/product.py",
    "src/ura_ocr/evaluate.py",
    "src/ura_ocr/candidates.py",
    "src/ura_ocr/candidate_experiment.py",
    "src/ura_ocr/ocr.py",
    "src/ura_ocr/cache.py",
    "src/ura_ocr/ocr_experiment.py",
    "src/ura_ocr/ocr_postprocess.py",
    "src/ura_ocr/ocr_postprocess_experiment.py",
    "src/ura_ocr/ocr_box_retention.py",
    "src/ura_ocr/ocr_box_retention_experiment.py",
    "src/ura_ocr/product_match.py",
    "src/ura_ocr/product_match_experiment.py",
    "data/README.md",
    "data/raw/.gitkeep",
    "scripts/setup.ps1",
    "scripts/test.ps1",
    "scripts/lint.ps1",
    "scripts/day1_check.ps1",
    "scripts/day1_check.sh",
    "scripts/run_oracle_baseline.ps1",
    "scripts/run_oracle_baseline.sh",
    "scripts/run_candidate_experiment.ps1",
    "scripts/run_candidate_experiment.sh",
    "scripts/run_ocr_subset.ps1",
    "scripts/run_ocr_subset.sh",
    "scripts/run_ocr_postprocess.ps1",
    "scripts/run_ocr_postprocess.sh",
    "scripts/run_ocr_box_retention.ps1",
    "scripts/run_ocr_box_retention.sh",
    "scripts/run_product_match_experiment.ps1",
    "scripts/run_product_match_experiment.sh",
    "tests/test_paths.py",
    "tests/test_data.py",
    "tests/test_metrics.py",
    "tests/test_submission.py",
    "tests/test_day1_check.py",
    "tests/test_text.py",
    "tests/test_catalog.py",
    "tests/test_product.py",
    "tests/test_evaluate.py",
    "tests/test_candidates.py",
    "tests/test_candidate_experiment.py",
    "tests/test_ocr.py",
    "tests/test_cache.py",
    "tests/test_ocr_experiment.py",
    "tests/test_ocr_postprocess.py",
    "tests/test_ocr_postprocess_experiment.py",
    "tests/test_ocr_box_retention.py",
    "tests/test_ocr_box_retention_experiment.py",
    "tests/test_product_match.py",
    "tests/test_product_match_experiment.py",
    "tests/test_kaggle_kernel.py",
    "tests/test_scripts.py",
    "docs/experiments/2026-06-12-day2-oracle-baselines.md",
    "docs/experiments/2026-06-12-day3-candidate-thresholds.md",
    "docs/experiments/2026-06-12-day3-1-catalog-quality.md",
    "docs/experiments/2026-06-12-day4-ocr-subset-runner.md",
    "docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md",
    "docs/experiments/2026-06-13-day5-1-exact-match-specificity.md",
    "docs/experiments/2026-06-13-day5-2-ocr-box-artifacts.md",
    "docs/experiments/2026-06-15-day5-3-whole-box-ocr-cap.md",
]

PLACEHOLDER_PATTERNS = [
    "TODO",
    "TBD",
    "<command",
    "<project",
    "<muc",
    "???",
]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def check_required_files() -> list[str]:
    errors: list[str] = []
    for rel_path in REQUIRED_FILES:
        path = ROOT / rel_path
        if not path.is_file():
            errors.append(f"Missing required file: {rel_path}")
            continue
        if path.stat().st_size == 0:
            errors.append(f"Required file is empty: {rel_path}")
    return errors


def check_notebook_json() -> list[str]:
    errors: list[str] = []
    notebook = ROOT / "notebooks" / "lightweight-baseline-reference-starter.ipynb"
    if not notebook.is_file():
        return errors

    try:
        data = json.loads(_read_text(notebook))
    except json.JSONDecodeError as exc:
        return [f"Notebook JSON is invalid: {exc}"]

    cells = data.get("cells")
    if not isinstance(cells, list) or not cells:
        errors.append("Notebook has no cells")
    return errors


def check_lint() -> list[str]:
    errors: list[str] = []
    files_to_scan = [
        ROOT / "AGENTS.md",
        ROOT / "README.md",
        ROOT / "docs" / "PROJECT_CONTEXT.md",
        ROOT / "docs" / "PRD.md",
        ROOT / "docs" / "ROADMAP.md",
        ROOT / "docs" / "CURRENT_STATE.md",
        ROOT / "docs" / "ARCHITECTURE.md",
        ROOT / "docs" / "RUNBOOK.md",
        ROOT / "docs" / "DECISIONS.md",
        ROOT / "docs" / "TASKS.md",
        ROOT / "docs" / "URA_KAGGLE_VALIDATION_PLAYBOOK.md",
        ROOT / "docs" / "superpowers" / "plans" / "2026-06-12-ura-kaggle-pipeline-implementation-plan.md",
    ]

    for path in files_to_scan:
        if not path.is_file():
            continue
        text = _read_text(path)
        for pattern in PLACEHOLDER_PATTERNS:
            if pattern in text:
                errors.append(f"{path.relative_to(ROOT)} contains placeholder pattern: {pattern}")
        if "\t" in text:
            errors.append(f"{path.relative_to(ROOT)} contains tab characters")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lint", action="store_true", help="Run extra text hygiene checks")
    args = parser.parse_args()

    errors = []
    errors.extend(check_required_files())
    errors.extend(check_notebook_json())
    if args.lint:
        errors.extend(check_lint())

    if errors:
        print("Setup validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print("Setup validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
