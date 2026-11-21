# Assurance test set (100 reports)

Prepared on 2026-11-09 from the existing sustainability test split. This is a source-text, agent-annotated reference with independent agent review of every record, **not human-validated ground truth**. No model/pipeline experiment was run and no model predictions were used for annotation.

## Files

Paths are relative to the repository root.

- Label-free input: `experiments/reasoning/data/test/sustainability_assurance.json`.
- Ground truth: `experiments/reasoning/data/sustainability_assurance_test_gt.json`.
- Audit, exact quote offsets, aliases, review/adjudication history and hashes: `experiments/reasoning/data/sustainability_assurance_test_gt_audit.json`.
- Test YAML: `experiments/reasoning/pipelines/sustainability_assurance_test.yaml`.

The original `experiments/reasoning/data/test/sustainability.json` remains unchanged. The new input preserves its 100 IDs, order and exact `tot_text_raw` strings, retaining only `id` and `tot_text_raw`. Company/category/economic-activity labels remain outside inference. Test IDs and exact text hashes have zero overlap with train40 or val10; near-duplicate company/year content was not exhaustively audited.

## Labels and evaluation

There are **41 named positives, 16 unnamed positives and 43 empty outputs**: 49 provider/report pairs across 22 provider brands. The reference contains 119 exact excerpts and 65 evidence targets. All positive reports use annotation-only evidence groups: one target per named provider, or one target for unnamed-only assurance. Alternative proof passages are interchangeable; an assertion and a separate signature may form a required bundle. The model schema stays `assurance_providers` and `assurance_evidence` only.

The same training rubric includes completed independent report/ESG-data assurance, historical figures and verified implemented ESG measures. Financial-only audits, internal checks, future plans and bare product/management-system certificates are excluded. All 100 IDs remain scored even if an upstream filter drops them. Provider micro-F1 is primary; Jaccard >=0.5 evidence overlap and source-substring grounding are separate diagnostics.

Twenty-four boundary cases are listed in `summary.policy_sensitive_provider_records` for the existing evaluator's sensitivity output, including unnamed/negative cases. Main boundaries are programme-effectiveness reviews versus operational certification, environmental LCA/carbon-neutrality verification, and damaged multilingual evidence. Filter eligibility remains unresolved for 9017 and 8491; their extraction labels are still scored. Negative completeness and alternative-quote completeness are not guaranteed; review was based on whole-source searches and contextual reading, not every word or external PDF pages.

## Offline scoring

After obtaining test predictions, use explicit reference paths; this command does not call a model:

```bash
.venv/bin/python experiments/reasoning/evaluation/sustainability_assurance.py \
  experiments/reasoning/outputs/sustainability_assurance_test.json \
  --ground-truth experiments/reasoning/data/sustainability_assurance_test_gt.json \
  --source experiments/reasoning/data/test/sustainability_assurance.json \
  --audit experiments/reasoning/data/sustainability_assurance_test_gt_audit.json \
  --output experiments/reasoning/outputs/sustainability_assurance_test_metrics.json
```

The test YAML preserves baseline prompts/operators/model settings and changes only input/output paths. The existing `run_assurance_baselines.py` runner hard-checks train40 and **cannot run test100 as-is**; the evaluator registry also remains train-only. A test execution runner should be adapted separately before experiments, preserving full-context model registration and cost accounting. Keep this test reference out of rewrite search/optimization inputs.

Integrity validation checks all IDs, exact source strings/hashes, quote spans, provider aliases and group coverage. Scoring the reference against itself passes with perfect scores as a **schema/integrity check**, not evidence of annotation accuracy or model performance.
