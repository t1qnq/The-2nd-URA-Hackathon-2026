# Runbook

## Install

Local install:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1
```

Kaggle/Git Bash equivalent:

```bash
bash scripts/setup.sh
```

Kaggle install:

```python
!pip install -q paddleocr easyocr rapidfuzz opencv-python-headless scikit-learn lightgbm tqdm
```

## Validate setup

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

This checks required project files, notebook JSON, and the full unit-test suite. Pytest uses a unique `outputs/pytest-tmp-<id>` directory per run and disables its cache provider so stale Windows temp/cache locks do not block tests.

## Run Day 1 data foundation check

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/day1_check.ps1
```

Kaggle/Git Bash equivalent:

```bash
bash scripts/day1_check.sh
```

This loads `data/raw/`, validates CSV schemas, and reports row counts, image counts, and label fill rates.

## Run Day 2 oracle product baselines

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_oracle_baseline.ps1
```

Kaggle/Git Bash equivalent:

```bash
bash scripts/run_oracle_baseline.sh
```

Generated files are ignored by git:

```text
outputs/oracle_baseline.csv
outputs/oracle_baseline_metrics.csv
outputs/oracle_baseline_errors.csv
```

The reproducible configuration and latest metrics are documented in `docs/experiments/2026-06-12-day2-oracle-baselines.md`.

## Run Day 3 candidate and threshold experiment

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_candidate_experiment.ps1
```

Kaggle/Git Bash equivalent:

```bash
bash scripts/run_candidate_experiment.sh
```

Generated files are ignored by git:

```text
outputs/day3_candidates.csv
outputs/day3_candidates_metrics.csv
outputs/day3_candidates_errors.csv
```

The latest recall, threshold, rejected-ablation, and error-analysis results are documented in `docs/experiments/2026-06-12-day3-candidate-thresholds.md`.

The default command now runs the accepted Day 3.1 configuration with brand windows disabled. To reproduce the optional brand-window ablation:

```powershell
$env:PYTHONPATH="src"
python -m ura_ocr.candidate_experiment --output outputs/day3_1_brand.csv --thresholds 80,85,90,92,95 --enable-brand-windows
```

Day 3.1 results and decisions are documented in `docs/experiments/2026-06-12-day3-1-catalog-quality.md`.

## OCR cache foundation

OCR cache helpers are unit-tested and write JSON files under ignored `ocr_cache/`.
Each cache file stores:

```text
image_id, engine, runtime_sec, ocr_text, boxes[], metadata
```

The cache path format is:

```text
ocr_cache/<engine>/<image_id>.<engine>.<config_hash>.json
```

The next Day 4 command will run PaddleOCR on a small validation subset and reuse these cache files on reruns.

## Run Day 4 OCR validation subset

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_subset.ps1
```

Kaggle/Git Bash equivalent:

```bash
bash scripts/run_ocr_subset.sh
```

Generated files are ignored by git:

```text
outputs/day4_ocr_subset.csv
outputs/day4_ocr_subset_metrics.csv
outputs/day4_ocr_subset_errors.csv
ocr_cache/
```

The first uncached run may download or initialize PaddleOCR models and can be slow. Reruns should reuse `ocr_cache/` and report a higher cache hit rate.

### Local PaddleOCR import failure

If the command fails before inference with a message like:

```text
No module named 'langchain.docstore'
No model hoster is available
```

then the runner is working but the local OCR environment is incomplete. Use Kaggle after the setup cell, or prepare a local environment where PaddleOCR/PaddleX can import and model weights are already available.

## Run Kaggle OCR smoke from local

Use this when local PaddleOCR cannot import or cannot download model weights. Local Windows acts as the control plane; Kaggle runs the OCR environment check remotely. The kernel now attaches the real competition source and automatically runs subset mode when `train_labels.csv` is available.

Current kernel reference:

```text
quchngcquang/ura-ocr-smoke-test
```

Push and run the kernel:

```powershell
kaggle kernels push -p kaggle_kernel
```

Check remote run status:

```powershell
kaggle kernels status quchngcquang/ura-ocr-smoke-test
```

Download remote outputs:

```powershell
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
```

Do not include angle brackets in these commands. Values such as `quchngcquang/ura-ocr-smoke-test` are real kernel references, not placeholders.

Expected output files:

| File | Meaning |
|---|---|
| `outputs/kaggle/kaggle_smoke_env.json` | Main environment report with package versions, runtime, `ok`, status, and error message if any |
| `outputs/kaggle/kaggle_smoke_ocr.csv` | OCR rows detected from a synthetic smoke-test image |
| `outputs/kaggle/synthetic_vinamilk_smoke.png` | The generated image used for smoke inference, if Kaggle includes it in outputs |
| `outputs/kaggle/day4_kaggle_subset.csv` | Real validation-subset OCR/product predictions when competition data is attached |
| `outputs/kaggle/day4_kaggle_subset_metrics.csv` | Real subset metrics: OCR CER, product F1, composite score, runtime, fill rates |
| `outputs/kaggle/day4_kaggle_subset_errors.csv` | Real subset rows whose OCR or product prediction is not exact |
| `outputs/kaggle/day4_kaggle_subset_skipped.csv` | Images skipped because the image file was missing or PaddleOCR could not read it |
| `outputs/kaggle/day4_kaggle_subset_report.json` | Machine-readable subset run report |

If competition data is missing, the kernel falls back to the synthetic smoke image. If competition data is present, it runs a small Day 4 validation subset using the smoke-tested PaddleOCR CPU config.

Latest smoke result:

| Version | Result | Finding |
|---:|---|---|
| 1 | Error | PaddleOCR 3.7.0 rejects legacy `show_log` |
| 2 | Error | CPU inference failed inside oneDNN/MKLDNN |
| 3 | Passed | `enable_mkldnn=False`, `enable_hpi=False`, `cpu_threads=2` works on Kaggle CPU |
| 4 | Error | Real subset started, but one train image produced `Image read Error` and aborted the run |
| 5 | Passed | Produced first 3-row metrics, but skipped 3 image-read failures |
| 6 | Passed | RGB PNG retry reduced skipped rows to 0, but product false positives remained |
| 7 | Passed | Catalog-noise filtering improved product F1 to 0.6667 on the same 3-row subset |
| 8 | Passed | Fixed 20-row baseline: OCR CER 0.6196, product F1 0.4813, composite 0.4409, skipped 0 |
| 9 | Passed | `cap_500` confirmed: OCR CER 0.5478, Product F1 0.4896, composite 0.4747, activation 0.15, skipped 0 |

Version 5 and later should continue after per-image read/OCR errors and record them in `day4_kaggle_subset_skipped.csv`.

Latest 20-row subset metrics:

| Metric | Value |
|---|---:|
| Rows | 20 |
| OCR CER | 0.5478 |
| Product F1 | 0.4896 |
| Composite score | 0.4747 |
| Mean runtime/image | 14.0542 sec |
| Elapsed time | 282.3299 sec |
| Skipped rows | 0 |
| Predicted OCR non-empty rate | 0.9500 |
| Predicted product non-empty rate | 0.4000 |
| Post-process activation rate | 0.1500 |
| Mean raw/output chars | 189.9 / 125.95 |

Current competition source:

```text
the-2nd-ura-hackathon
```

The tracked default subset limit is 20 images. Override it with `URA_OCR_SUBSET_LIMIT` only for an explicitly named experiment.

If `kaggle kernels output` prints a Windows `charmap` codec error after listing downloaded files, inspect the files directly. In the observed run, the files were downloaded successfully despite the CLI process returning a non-zero exit code.

## Run Day 5 OCR text-cap ablation

This experiment reuses the fixed version 8 CSV and does not invoke PaddleOCR:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_postprocess.ps1
```

Kaggle/Git Bash equivalent:

```bash
bash scripts/run_ocr_postprocess.sh
```

Generated files are ignored by Git:

| File | Meaning |
|---|---|
| `outputs/day5_ocr_postprocess_rows.csv` | Row-level no-cap and cap predictions |
| `outputs/day5_ocr_postprocess_metrics.csv` | Metrics and acceptance gates for every setting |
| `outputs/day5_ocr_postprocess_errors.csv` | Non-perfect OCR/product rows |
| `outputs/day5_ocr_postprocess_report.json` | Machine-readable winner and artifact paths |

The tracked command requires exact version 8 baseline parity before evaluating variants. Kaggle kernel version 9 confirmed the accepted `cap_500` result with OCR CER 0.5478, Product F1 0.4896, composite 0.4747, activation rate 0.15, and skipped rows 0. See `docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md`.

## Run Day 5.1 exact product match ablation

This experiment reuses the fixed version 9 CSV and does not invoke PaddleOCR:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_product_match_experiment.ps1
```

It writes ignored artifacts:

| Artifact | Purpose |
|---|---|
| `outputs/day5_1_exact_match_oracle_rows.csv` | Oracle holdout row-level predictions for all exact-match strategies |
| `outputs/day5_1_exact_match_ocr_rows.csv` | Cached OCR row-level predictions for all exact-match strategies |
| `outputs/day5_1_exact_match_metrics.csv` | Oracle and cached-OCR metric summary |
| `outputs/day5_1_exact_match_changes.csv` | Rows changed versus the current first-substring baseline |
| `outputs/day5_1_exact_match_report.json` | Machine-readable parity, gates, selected setting, and artifact paths |

The tracked run rejected `longest_token_sequence`: cached OCR Product F1 improved to 0.5036, but oracle Product F1 was 0.6488, below the 0.6696 floor, and oracle false positives/missed products increased. Do not integrate this selector into the Kaggle runner. See `docs/experiments/2026-06-13-day5-1-exact-match-specificity.md`.

## Inspect Day 5.2 OCR box artifacts

Kaggle kernel version 10 writes raw OCR box rows for the fixed subset:

```powershell
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
Import-Csv outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv | Measure-Object
Import-Csv outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv | Group-Object image_id | Sort-Object Count -Descending | Select-Object -First 10 Name,Count
```

The confirmed version 10 artifact has 273 OCR box rows. Metrics stay unchanged from version 9: OCR CER 0.5478, Product F1 0.4896, composite 0.4747, skipped rows 0.

| Artifact | Purpose |
|---|---|
| `outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv` | Per-box OCR text, confidence, bbox, runtime, and PNG retry diagnostics |

Use this artifact for box-aware retention experiments. It is ignored by Git and should not be committed.

## Run Day 5.3 whole-box OCR cap

The selected Day 5.3 direction is a whole-box version of the accepted `cap_500` rule. Instead of slicing the joined OCR string at character 500, the rule keeps complete OCR boxes in runner order until adding the next box would exceed 500 characters.

Inputs for the offline experiment:

| Artifact | Purpose |
|---|---|
| `outputs/kaggle/day4_kaggle_subset.csv` | Version 10 fixed-subset predictions and current `cap_500` metrics |
| `outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv` | Version 10 per-box OCR text, confidence, and bbox artifact |
| `data/raw/train_labels.csv` | Validation labels and product catalog source |
| `kaggle_kernel/run_ura_pipeline.py` | Self-contained product predictor used by the Kaggle runner |

Run the current offline experiment:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_box_retention.ps1
```

Accepted offline result after reliability remediation:

| Metric | Current `cap_500` | Whole-box cap 500 |
|---|---:|---:|
| OCR CER | 0.5478 | 0.5441 |
| Product F1 | 0.4896 | 0.4896 |
| Composite score | 0.4747 | 0.4761 |
| Changed OCR rows | 0 | 3 |
| Changed product rows | 0 | 0 |

The reliability gates pass: artifact parity is enforced, rejected variants retain diagnostics, metrics aggregate at full precision, 14 focused experiment tests pass, and two runs produced identical rows/metrics/changes hashes. The whole-box rule is integrated locally in the standalone Kaggle runner with package parity coverage; all 116 project tests pass. The next controlled step is Kaggle version 11 confirmation.

Current remediation references:

- `docs/superpowers/specs/2026-06-15-day5-3-reliability-remediation-design.md`
- `docs/superpowers/plans/2026-06-15-day5-3-reliability-remediation-plan.md`
- `docs/experiments/2026-06-15-day5-3-whole-box-ocr-cap.md`

## Lint context

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
```

This runs extra hygiene checks on the context docs.

## Run the current starter notebook

Open `notebooks/lightweight-baseline-reference-starter.ipynb` in Kaggle or Jupyter and run cells in order.

Expected competition input files:

```text
data/raw/test.csv
data/raw/sample_submission.csv
data/raw/train_labels.csv
data/raw/train.csv
data/raw/test_images/
data/raw/train_images/
```

If `data/raw/train_labels.csv` is not present after extraction, inspect the archive or Kaggle dataset contents before building supervised product catalog logic.

## Submission validation rules

Before upload, ensure:

```text
columns: image_id,ocr_text,product_name
row count matches sample_submission
image_id set matches sample_submission
no duplicate image_id
no null/NaN
no newline/tab in text fields
empty fields serialized as " "
UTF-8 CSV output
```

## Common errors

### Dataset still downloading or partially extracted

Cause:

- A `.crdownload` file is present.
- Expected CSV/image folders are missing.

Fix:

- Wait for the browser download to finish. Do not move or delete the file unless explicitly asked.
- After download completes, move local competition data into `data/raw/`.
- Confirm `data/raw/test.csv`, `data/raw/sample_submission.csv`, and image folders are available.

### Kaggle package install is slow

Cause:

- OCR dependencies can be large.

Fix:

- Keep install cells near the top.
- Cache OCR outputs between runs.
- Use fallback OCR selectively.
