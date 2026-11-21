# Sustainability assurance

Workload key: `sustainability_assurance`

**Question.** Which external organizations assured or verified the sustainability
information in each report, and what text shows it? Financial audits, internal checks,
product certifications and future plans don't count.

## Pipeline

`pipelines/sustainability_assurance.yaml` (Gemini 3.5 Flash Lite, temperature 0):

1. `filter_sustainability_reports` (filter): keeps sustainability reports.
2. `extract_esg_assurance` (map): returns one row per report:

| Field | Type | Meaning |
| --- | --- | --- |
| `assurance_providers` | `list[string]` | Distinct provider names linked to the assurance |
| `assurance_evidence` | `list[string]` | Short verbatim quotes showing the assurance happened |

If the assurance is explicit but no provider is named, `providers` is `[]` and the evidence is kept.

## Data

| Split | Reports | Labels |
| --- | --- | --- |
| train | 40 | 17 named, 7 unnamed-provider, 16 empty; 21 provider–report pairs |
| test | 100 | 41 named, 16 unnamed-provider, 43 empty; 49 provider–report pairs |

The labels were annotated and reviewed by agents against the source text. They aren't
human-validated. The data (`data/*.json`) and pipeline YAMLs are gitignored, so they
must be present locally.

## Metric

The primary metric is **`provider_micro_f1`**: micro-F1 over (report ID, provider) pairs,
with names matched through a fixed alias table. Every reference report is scored, so
dropping a report can't raise recall. Diagnostics: evidence overlap (word-set Jaccard
≥ 0.5 against the reference quotes), quote grounding in the source, semantic evidence
review, coverage, and a sensitivity score that excludes boundary cases.

## Usage

```bash
# Score a pipeline output (no model calls)
python experiments/reasoning/evaluation/sustainability_assurance.py OUTPUT.json \
  --output METRICS.json

# Run the baseline on train40 with a cost ledger
python experiments/reasoning/run_assurance_baselines.py \
  --model gemini-3.5-flash-lite --output-dir experiments/reasoning/outputs/RUN_NAME

# Tests
python -m pytest experiments/reasoning/evaluation/tests/test_sustainability_assurance.py
```

The search calls `get_evaluate_func("sustainability_assurance", mode="train")`. Only
the train split is wired into the search. To score test outputs, pass `--ground-truth`,
`--source` and `--audit` to the evaluator.

## Notes

- `data/sustainability_assurance_train_notes.md`: evaluator details, matching rules,
  the evidence-review protocol and the reference revisions.
- `data/sustainability_assurance_test_notes.md`: test reference and boundary cases.
