# URA Kaggle Validation Playbook

Last updated: 2026-06-15

## 1. Purpose

This document converts the principles in `Slide/Kaggle_CV_Playbook.pptx` into a
project-specific operating procedure for the URA Hackathon OCR and product-name
extraction task.

Use it as the default reference when deciding:

- how to split labeled data;
- how to prevent validation leakage;
- how to evaluate OCR and product extraction separately;
- whether an experiment is strong enough to keep;
- when a result is only a smoke/parity check versus a model-selection result;
- how to select the final Kaggle submission without overfitting the public
  leaderboard.

The central principle is:

> Optimize repeatable local evidence of generalization, not the best public
> leaderboard score observed after many submissions.

## 2. Problem-Specific Interpretation

This is not a standard single-model classification task. It is a two-output
pipeline:

```text
image
  -> OCR boxes
  -> ocr_text
  -> product candidates
  -> product_name
```

The competition score is:

```text
Score = 0.6 * Product F1 + 0.4 * (1 - OCR CER)
```

This creates three distinct failure sources:

1. OCR failure: the needed text is not detected or is ordered incorrectly.
2. Candidate failure: the correct product cannot be constructed from OCR.
3. Selection failure: the correct candidate exists but the matcher/ranker
   chooses another candidate.

A trustworthy validation system must identify which layer caused a score
change. A single composite number is necessary for final decisions but is not
sufficient for diagnosis.

## 3. Non-Negotiable Rules

1. Compute the exact competition-style Product F1, OCR CER, and composite score.
2. Build every label-derived catalog, alias table, threshold, and dictionary
   from the training portion of a fold only.
3. Keep near-duplicate images or other discovered groups entirely within one
   fold.
4. Preserve one canonical split definition while comparing experiments.
5. Change one experimental factor at a time unless the run is explicitly
   labeled as a bundled prototype.
6. Save row-level predictions, not only aggregate metrics.
7. Treat the public leaderboard as a noisy external check, not a hyperparameter
   optimizer.
8. Do not promote a rule based only on the current fixed 20-row OCR subset.
9. Keep `ocr_text` post-processing separate from `product_name` noise filtering.
10. Record rejected experiments as carefully as accepted experiments.

## 4. Validation Architecture

Use four validation layers. Each answers a different question.

### Layer 0: Metric and artifact correctness

Purpose: prove that the experiment machinery is trustworthy before judging any
model or rule.

Required checks:

- metric unit tests cover empty and non-empty labels;
- row IDs match the expected validation set exactly;
- no duplicate prediction IDs or OCR box keys;
- prediction and OCR-box artifacts come from the same run;
- row-level metrics retain full precision;
- rounding occurs only in reports;
- repeated runs with identical inputs produce identical hashes;
- submission schema and serialization pass the strict validator.

Failure at Layer 0 invalidates all downstream scores.

### Layer 1: Product-oracle OOF validation

Input:

```text
ground-truth ocr_text -> product extraction -> product_name
```

Purpose: evaluate catalog construction, candidate generation, matching,
canonicalization, and optional ranking without OCR noise.

Recommended main protocol:

- five deterministic folds;
- preserve the ratios of empty versus non-empty product labels;
- balance common, medium-frequency, rare, and unseen-in-fold product cases;
- keep duplicate groups intact;
- build the product catalog from the four training folds for every run;
- predict only the held-out fold;
- concatenate all held-out predictions into one OOF artifact.

Primary metrics:

- OOF Product F1;
- product exact-match rate after normalization;
- candidate recall@1 and recall@5;
- false-positive rate on empty product labels;
- catalog coverage;
- Product F1 split by product-frequency bucket;
- error counts by failure type.

This is the authoritative layer for product-extraction changes.

### Layer 2: Frozen OCR evaluation panels

Input:

```text
image -> OCR/post-process -> ocr_text
```

PaddleOCR is pretrained rather than fitted on the URA labels, so full model
training k-fold is not required for every OCR experiment. OCR configuration
selection still needs stable, representative, locked panels.

Use three panel sizes with different authority:

| Panel | Purpose | Allowed conclusion |
|---|---|---|
| Fixed 20 rows | Environment smoke, parity, artifact checks | The pipeline reproduces an earlier run |
| Fixed 100 rows | Directional OCR ablation and runtime decision | A change is promising enough to retain provisionally |
| Final audit panel or full feasible holdout | Freeze final OCR configuration | A configuration is ready for final inference |

The 20-row panel must not be used to claim generalization. Its current value is
reproducibility and cheap debugging.

The 100-row panel should deliberately cover:

- empty and non-empty OCR labels;
- empty and non-empty product labels;
- short, medium, and long ground-truth OCR text;
- common and rare product labels;
- varied image dimensions and aspect ratios;
- likely document/table thumbnails;
- low-text promotional thumbnails;
- duplicate groups without splitting a group across tuning and audit panels.

Primary metrics:

- OCR CER;
- mean and percentile runtime per image;
- predicted character-count distribution;
- skipped/failure rate;
- post-processing or fallback activation rate;
- OCR CER by challenge bucket.

### Layer 3: End-to-end validation

Input:

```text
image -> OCR -> product extraction -> both outputs
```

Purpose: estimate the actual competition behavior and detect interactions where
an OCR change helps CER but removes product evidence, or improves product
matching while making OCR text less faithful.

Required metrics:

- composite score;
- Product F1;
- OCR CER;
- product and OCR non-empty rates;
- candidate recall@5 from predicted OCR;
- mean runtime and tail runtime;
- fallback activation rate;
- score by error/challenge bucket.

Every final configuration must pass Layer 3. A change that only improves the
oracle path is not automatically useful when real OCR is used.

## 5. Canonical Split Design

### 5.1 Main OOF folds

Create and version a fold-assignment file with at least:

```text
image_id
fold
duplicate_group_id
product_presence
product_frequency_bucket
ocr_length_bucket
```

Recommended stratification signals:

- `product_presence`: empty or non-empty;
- `ocr_presence`: empty or non-empty;
- normalized product frequency: common, medium, rare, singleton;
- OCR label length: empty, short, medium, long;
- image aspect-ratio bucket when available.

Do not stratify directly on all 495 exact product labels. Many labels are too
rare for stable five-fold stratification. Use frequency buckets and group
constraints instead.

### 5.2 Duplicate groups

Computer-vision validation is easily inflated by visually identical or nearly
identical thumbnails crossing folds.

Build `duplicate_group_id` using progressively stronger evidence:

1. exact file hash;
2. perceptual hash distance;
3. image dimension and normalized visual similarity checks;
4. manual inspection of suspicious high-similarity clusters.

All images in a duplicate group must receive the same fold.

### 5.3 Unseen-product stress split

Maintain a separate stress test in which selected normalized product names are
absent from the training partition.

Purpose:

- measure dependence on memorizing the train-label catalog;
- test whether OCR-derived candidates survive when a canonical label is new;
- expose fuzzy matching that forces new products into old catalog entries.

This stress split is not the main CV score because the hidden test may contain a
mixture of known and unseen products. Report it beside main OOF instead of
averaging it into the main score without evidence about the organizer split.

### 5.4 Empty-label stress split

Track rows where either target is empty as a dedicated bucket. Empty labels are
common enough to materially affect the score and are a major source of false
positives.

Report at least:

- false-positive product rate when ground-truth product is empty;
- non-empty OCR prediction rate when ground-truth OCR is empty;
- CER behavior on empty OCR labels under the project metric implementation.

## 6. Leakage Prevention

### 6.1 Catalog leakage

Incorrect:

```text
build product catalog from all train_labels.csv
-> split train/validation
-> evaluate validation
```

Correct:

```text
for each fold:
    build catalog from training folds only
    derive aliases/brand terms/quality classes from training folds only
    tune or apply frozen threshold
    predict held-out fold
```

The current single-holdout oracle code already builds the catalog from its
training partition. The same rule must remain true when moving to five-fold OOF.

### 6.2 Threshold leakage

Do not sweep fuzzy thresholds on a validation set and then report the winning
score on that same set as an unbiased estimate.

Use one of these approaches:

- tune thresholds inside an inner split and score on the outer fold; or
- tune during development OOF, freeze the threshold, and evaluate once on a
  locked audit panel.

For this project, the second approach is simpler and adequate if the final audit
panel remains untouched during tuning.

### 6.3 Rule and dictionary leakage

A rule derived after reading validation errors is a fitted component. It must be
re-evaluated on rows that were not used to invent the rule.

Record whether each rule is:

- generic and predeclared;
- derived from training-fold statistics;
- inspired by development validation errors;
- a product-specific patch.

Product-specific patches should normally be rejected unless they represent a
general, measurable pattern.

### 6.4 OCR panel leakage

Repeatedly selecting caps, reading-order rules, and fallback triggers on the
same 20 or 100 images overfits that panel even without gradient training.

Mitigation:

- use the 20-row panel only for parity;
- use the 100-row panel for a limited number of named decisions;
- freeze accepted settings;
- perform one final audit on untouched rows before final inference.

## 7. Standard Experiment Loop

Every experiment follows this sequence.

### Step 1: State one hypothesis

Example:

```text
Keeping complete OCR boxes under a 500-character budget will reduce CER on long
document-like images without changing Product F1.
```

### Step 2: Name the single changed factor

Examples:

- OCR cap method;
- fuzzy threshold;
- exact-match selector;
- fallback trigger;
- candidate source;
- reading-order algorithm.

Keep all other settings frozen.

### Step 3: Define acceptance gates before running

Include:

- primary metric and minimum acceptable direction;
- protected metrics that must not regress materially;
- activation/fallback limit;
- runtime limit;
- artifact-integrity requirements;
- panel or fold assignment used.

### Step 4: Run the cheapest valid layer first

Suggested order:

```text
pure unit tests
-> cached/offline artifact experiment
-> product-oracle OOF when product logic changes
-> fixed 20-row parity when runner behavior changes
-> fixed 100-row directional gate
-> final end-to-end audit
```

### Step 5: Save row-level artifacts

Never keep only the winning aggregate score.

### Step 6: Compare paired rows

For each row, compare the candidate and baseline using the same labels and
inputs. Use paired bootstrap confidence intervals when the panel is large
enough.

Recommended reporting:

```text
delta_composite
delta_product_f1
delta_ocr_cer
bootstrap_probability_candidate_better
95_percent_paired_interval
changed_ocr_rows
changed_product_rows
```

### Step 7: Classify the result

- `accepted`: passes all declared gates;
- `provisional`: promising on the 100-row panel, pending final audit;
- `rejected`: fails a metric, runtime, or reliability gate;
- `inconclusive`: panel is too small or variance is too high.

### Step 8: Record the decision

Write an experiment note under `docs/experiments/` and add a lasting technical
decision to `docs/DECISIONS.md` only when the project default changes.

## 8. Decision Gates

### 8.1 Reliability gate

Mandatory for every accepted result:

- expected row set is complete;
- skipped rows are explicit;
- artifacts agree on image IDs and run configuration;
- rerun output is deterministic where the method is deterministic;
- no metric is calculated after silently dropping failed rows;
- configuration and code version are recorded.

### 8.2 Product-change gate

A product extraction change must:

- improve or preserve main OOF Product F1;
- report candidate recall@5;
- not materially increase empty-label false positives;
- pass the unseen-product stress report or clearly document the trade-off;
- use fold-local catalogs and dictionaries.

Do not add a ranker while candidate recall@5 remains too low. The current
project gate is `recall@5 >= 0.85`; the recorded value is `0.5973`, so the ranker
remains rejected.

### 8.3 OCR-change gate

An OCR change must:

- preserve Product F1 within the predeclared tolerance;
- improve OCR CER or composite score on the decision panel;
- keep skipped rows at zero or explicitly justify failures;
- fit the Kaggle runtime budget with tail latency reported;
- keep fallback activation bounded and measured;
- pass an untouched final audit before being frozen.

### 8.4 Small-panel interpretation

On 20 rows, one changed prediction can move the metrics substantially. Therefore:

- use exact metric parity to validate implementations;
- inspect every changed row;
- label improvements as directional only;
- do not infer leaderboard-scale gains.

### 8.5 Final promotion gate

Promote a configuration to final only when:

1. tests and artifact checks pass;
2. product-oracle OOF is not degraded by product-layer changes;
3. the fixed 100-row end-to-end gate passes;
4. the untouched final audit supports the same direction;
5. runtime fits a full 2,006-image Kaggle inference session with margin;
6. submission validation passes on the generated file.

## 9. OOF and Artifact Standard

### 9.1 Product OOF artifact

Minimum columns:

```text
image_id
fold
gt_ocr
gt_product
pred_product
candidate_1
candidate_1_score
candidate_1_source
candidate_5_contains_gt
catalog_contains_gt
product_f1_row
error_type
config_id
```

### 9.2 OCR/end-to-end artifact

Minimum columns:

```text
image_id
panel_id
gt_ocr
pred_ocr
gt_product
pred_product
ocr_cer_row
product_f1_row
composite_row
raw_char_count
output_char_count
box_count
mean_confidence
runtime_sec
fallback_used
postprocess_setting
config_id
```

### 9.3 OCR box artifact

Minimum columns:

```text
image_id
box_index
text
confidence
bbox
engine
runtime_sec
retry_used
config_id
```

### 9.4 Experiment registry

Keep one append-only table with:

```text
experiment_id
date
git_commit
hypothesis
changed_factor
split_or_panel
config_id
product_f1
ocr_cer
composite
runtime_mean
runtime_p95
activation_rate
status
notes_path
kaggle_public_score
```

Public score may be blank. A missing leaderboard result does not invalidate a
sound local experiment.

## 10. Leaderboard Protocol

Use submissions to test broad external assumptions, not every threshold.

For every Kaggle submission, record:

- source experiment/configuration;
- local OOF or panel metrics;
- expected reason for improvement;
- public score;
- whether the public movement agrees with local evidence.

Interpret disagreement as follows:

| Local validation | Public LB | Interpretation |
|---|---|---|
| Up | Flat | Usually keep investigating; public slice may be noisy |
| Flat | Up | Possible public overfit or luck |
| Down | Up | Do not promote without stronger evidence |
| Up | Up | Strongest positive signal |

Select final submissions primarily by local validation robustness. When Kaggle
allows multiple final submissions, prefer:

1. the strongest robust local configuration;
2. a genuinely diverse configuration with complementary OOF errors, not merely
   the second-highest public score.

## 11. Ensemble Guidance for This Task

Do not ensemble merely because the generic Kaggle playbook recommends it.
Ensemble only when row-level evidence shows complementary errors.

Possible OCR combinations:

- choose between original and upscale OCR using a validated quality gate;
- merge non-duplicate boxes from engines only if CER improves;
- select the engine/configuration per image using leak-free quality features.

Possible product combinations:

- vote among independently generated candidate sources;
- blend calibrated candidate scores;
- train a lightweight ranker on OOF candidate rows only after recall@5 clears
  the prerequisite gate.

String outputs cannot be averaged like classification probabilities. Every
combination rule must produce a deterministic final string and be scored on OOF
or a locked end-to-end panel.

## 12. Recommended Project Workflow

### Phase A: Freeze validation foundations

1. Version canonical five-fold assignments.
2. Add exact/near-duplicate grouping.
3. Generate product-oracle OOF predictions.
4. Create the unseen-product and empty-label stress reports.
5. Freeze the threshold-selection protocol.

### Phase B: Confirm the current OCR rule

1. Use the fixed 20 rows to confirm Kaggle version 11 parity.
2. Expand to the deterministic 100-row decision panel.
3. Compare character cap 500 and whole-box cap 500 on identical rows.
4. Inspect every changed row and runtime outlier.
5. Mark whole-box cap as provisional or rejected based on the declared gates.

### Phase C: Improve primary OCR cheaply

Prioritize deterministic, cached-output experiments:

- reading-order grouping;
- duplicate box/text merge;
- confidence-aware retention;
- document-like image handling;
- empty-label false-positive suppression that does not erase visible text.

Only after cheap rules are exhausted should the project test conditional
upscale or EasyOCR fallback.

### Phase D: Reassess product candidates

1. Measure candidate recall from predicted OCR, not only ground-truth OCR.
2. Attribute misses to OCR versus candidate generation.
3. Improve box/adjacency/brand-window candidate sources.
4. Keep the ranker disabled until recall@5 reaches the project gate.

### Phase E: Freeze and submit

1. Run the untouched final audit.
2. Estimate full-test runtime with margin.
3. Freeze all thresholds and rules.
4. Run full inference with resumable OCR cache/checkpoints.
5. Validate `submission.csv` strictly.
6. Record local metrics, runtime, fill rates, code/config version, and public LB
   result.

## 13. Current Project Assessment

### Already aligned with the playbook

- Exact competition-style component metrics and composite score exist.
- Oracle product experiments build the catalog from the training split.
- OCR outputs and OCR box artifacts are cached/preserved.
- Experiments record component metrics rather than composite alone.
- The current OCR post-processing work uses a fixed comparison subset.
- Whole-box retention has deterministic parity and artifact-integrity checks.
- Product ranker work was correctly rejected because candidate recall@5 is
  `0.5973`, below the `0.85` gate.
- Rejected product-matching ablations are documented rather than silently
  discarded.

### Gaps to close

- Product evaluation still uses one random holdout instead of canonical OOF
  folds.
- Duplicate/near-duplicate groups have not been built into splitting.
- No versioned fold-assignment artifact exists.
- No formal unseen-product stress report exists.
- OCR evidence is still dominated by the 20-row parity panel.
- The deterministic 100-row decision panel and untouched final audit are not
  complete.
- OOF predictions and an append-only experiment registry are not yet standard
  project artifacts.
- No leaderboard/CV correlation log is recorded yet.

## 14. Immediate Next Actions

Execute in this order:

1. Confirm whole-box cap behavior on Kaggle version 11 using the fixed 20 rows.
2. Freeze and run the deterministic 100-row OCR decision panel.
3. Decide whether whole-box cap 500 remains the default.
4. Design and version canonical five-fold product OOF assignments with duplicate
   grouping.
5. Regenerate the threshold-95 product baseline as OOF.
6. Add unseen-product and empty-label stress metrics.
7. Continue OCR/candidate experiments using this playbook's artifact and gate
   requirements.

## 15. Handoff Checklist for Future Codex Sessions

Before changing the pipeline, a new session should answer:

1. Which validation layer does this change target?
2. Which single factor changes?
3. Which split/panel is authoritative for the decision?
4. Are catalog and all label-derived resources training-fold-only?
5. What are the predeclared acceptance and protected-metric gates?
6. Which row-level artifacts will be saved?
7. Is the result a parity check, provisional decision, or final promotion?
8. Does `docs/CURRENT_STATE.md` reflect the latest accepted configuration?
9. Does a lasting default change require an entry in `docs/DECISIONS.md`?
10. Can the final notebook reproduce the result and validate the submission?

If any answer is unclear, resolve it before spending Kaggle runtime or using a
public leaderboard submission.

