# Sustainability environmental target deadlines

Workload key: `sustainability_environmental_target_deadlines`

**Question.** Which environmental outcome targets does each report set, and by what
year? The results are grouped by topic: `emissions`, `renewable_energy`, `water` and
`waste`. Only targets with a number or a named end state (net zero, zero waste, ...)
and an explicit deadline count.

## Pipeline

`pipelines/sustainability_environmental_target_deadlines.yaml` (Gemini 3.5 Flash Lite,
temperature 0). This is a map → unnest → reduce pipeline:

1. `extract_environmental_target_deadlines` (map): `targets: [{topic, target_year}]` per report.
2. `unnest_environmental_targets` (unnest): one row per target. This step is
   deterministic and makes no model calls.
3. `aggregate_environmental_targets_by_topic` (reduce, `reduce_key: topic`): one row per
   observed topic, `{topic, targets: [{report_id, target_year}]}`.

## Data

| Split | Reports | Labels |
| --- | --- | --- |
| train | 40 | 96 (report, topic, year) memberships from 31 reports |
| test | 100 | 296 memberships from 75 reports |

The labels were annotated and reviewed by agents against the source text. They aren't
human-validated. The data (`data/*.json`) and pipeline YAMLs are gitignored, so they
must be present locally.

## Metric

The primary metric is **`membership_micro_f1`**: exact micro-F1 over
`(report_id, topic, target_year)` triples, read from the final reduce output. A wrong
year or topic counts as one FP and one FN. Diagnostics: per-topic and per-report
errors, a sensitivity score that excludes review-flagged triples, and (with
`--map-results`) the triples gained or lost between map and reduce.

## Usage

```bash
# Check the reference and score a pipeline output (no model calls)
python experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py --validate-reference
python experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py OUTPUT.json \
  --output METRICS.json [--map-results MAP_CHECKPOINT.json]

# Run the baseline on train40 with a cost ledger (pricing JSON holds the per-model rates)
python experiments/reasoning/run_environmental_target_baselines.py \
  --model gemini-3.1-flash-lite --pricing-json PRICING.json \
  --output-dir experiments/reasoning/outputs/RUN_NAME

# Tests
python -m pytest experiments/reasoning/evaluation/tests/test_sustainability_environmental_target_deadlines.py \
  experiments/reasoning/evaluation/tests/test_environmental_target_deadlines_dispatch.py
```

The search calls `get_evaluate_func("sustainability_environmental_target_deadlines", mode="train")`.
Only the train split is wired into the search.

## Notes

- `data/sustainability_environmental_target_deadlines_notes.md`: workload design and
  annotation rules.
- `data/sustainability_environmental_target_deadlines_train_notes.md`: train reference
  and first baseline.
- `data/sustainability_environmental_target_deadlines_test_notes.md`: test reference.
