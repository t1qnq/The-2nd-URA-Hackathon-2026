# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Preserve version 8 and version 9 outputs as fixed comparison artifacts.
- Execute `docs/superpowers/plans/2026-06-13-day5-1-exact-match-specificity-plan.md` with TDD.
- Pure selector, deterministic experiment evaluator core, real-data adapter, CLI, script wrappers, and ignored artifact writer are implemented.
- The tracked offline ablation rejected `longest_token_sequence`; do not modify the Kaggle runner for Day 5.1.
- Day 5.2 selected next step: preserve raw OCR box geometry as an ignored Kaggle artifact.
- Day 5.2 is implemented and confirmed on Kaggle version 10 with 273 OCR box rows.
- Day 5.3 selected next step: test whole-box OCR cap 500 using the new artifact.
- The Day 5.3 design is at `docs/superpowers/specs/2026-06-13-day5-3-whole-box-ocr-cap-design.md`.
- The Day 5.3 implementation plan is at `docs/superpowers/plans/2026-06-13-day5-3-whole-box-ocr-cap-plan.md`.
- Day 5.3 Task 1 pure helper is implemented and focused tests pass.
- Day 5.3 Task 2 offline experiment core is implemented and focused tests pass.
- Day 5.3 Task 3 script wrappers are implemented and covered by script tests.
- The reliable offline run accepts whole-box cap 500; controlled runner integration is now allowed.
- The approved remediation design and TDD plan are tracked under `docs/superpowers/`.

## Next

- [x] Enforce prediction/box artifact parity with focused failing tests; 13 focused tests pass.
- [x] Preserve changed-row diagnostics for rejected variants, including change flags and gate outcomes.
- [x] Aggregate experiment metrics at full precision; 14 focused experiment tests pass.
- [x] Re-run the fixed 20-row experiment twice; rows, metrics, and changes SHA-256 hashes match.
- [x] Integrate the whole-box cap into the Kaggle runner with package/standalone parity coverage; 116 project tests pass.
- [x] Confirm exact implementation parity on Kaggle version 11 using the fixed 20-row panel.
- Build canonical five-fold product OOF with duplicate grouping and fold-local resources.
- Use the approved Lean OOF scope: exact SHA-256 groups, deterministic `StratifiedGroupKFold`, threshold 95, two focused modules, and row-level diagnostics.
- [x] Write the Lean OOF TDD implementation plan before changing source code.
- Execute `docs/superpowers/plans/2026-06-15-lean-product-oof-implementation-plan.md` task by task.
- Lock and run the deterministic 100-row OCR decision panel, then an untouched final audit.
- Reassess conditional OCR fallback only after cheap deterministic rules are exhausted.

## Later

- Add conditional OCR fallback.
- Keep the ranker rejected unless candidate recall@5 reaches at least 0.85.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
