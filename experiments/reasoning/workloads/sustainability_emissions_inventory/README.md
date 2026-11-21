# Sustainability emissions inventory

Workload key: `sustainability_emissions_inventory`

**Question.** What Scope 1 and Scope 2 emissions totals does each company report for its
latest completed reporting period? Values are copied with their unit and scale. The
pipeline doesn't add, convert units or look anything up.

## Pipeline

`pipelines/sustainability_emissions_inventory.yaml` (Gemini 3.5 Flash Lite, temperature 0):

1. `filter_sustainability_reports` (filter): keeps sustainability reports.
2. `extract_emissions_inventory` (map): returns one row per report:

| Field | Type | Meaning |
| --- | --- | --- |
| `scope_1` | `{number: string, span: string}` | Reported value with its unit, plus one verbatim supporting quote |
| `scope_2` | `{number: string, span: string}` | Same; keeps both location- and market-based values when both are reported |

A scope with no usable value is `{"number": "", "span": ""}`.

## Data

| Split | Reports | Labels |
| --- | --- | --- |
| train | 40 | 34 nonempty scope slots, 39 reference quantities |
| test | 100 | 108 nonempty scope slots, 121 reference quantities |

The labels were annotated and reviewed by agents against the source text. They aren't
human-validated. Slots flagged during review are scored, and the evaluator also reports
a score without them. The data (`data/*.json`) and pipeline YAMLs are gitignored, so
they must be present locally.

## Metric

The primary metric is **`combined_score` = 0.8 × `number_micro_f1` + 0.2 × `joint_micro_f1`**.

- `number_micro_f1`: each reported quantity is a target. Matching normalizes number
  formatting and unit spelling but keeps precision, scale and CO2 vs CO2e.
- `joint_micro_f1`: a numeric match counts only if its span also passes word-set
  Jaccard ≥ 0.5 against an accepted reference span.

The search uses the evaluator's lenient unit parsing, which accepts unusual but
unambiguous wording such as `"1,252,038*"` (`EMISSIONS_LENIENT_UNITS` in
`evaluation/utils.py`). Direct evaluator calls are strict.

## Usage

```bash
# Check the reference and score a pipeline output (no model calls)
python experiments/reasoning/evaluation/sustainability_emissions_inventory.py --validate-reference
python experiments/reasoning/evaluation/sustainability_emissions_inventory.py OUTPUT.json \
  --output METRICS.json

# Run the baseline (or another YAML via --pipeline) on train40 with a cost ledger
python experiments/reasoning/run_emissions_baselines.py \
  --model gemini-3.5-flash-lite --output-dir experiments/reasoning/outputs/RUN_NAME

# Tests
python -m pytest experiments/reasoning/evaluation/tests/test_sustainability_emissions_inventory.py \
  experiments/reasoning/evaluation/tests/test_emissions_combined_quality.py \
  experiments/reasoning/evaluation/tests/test_emissions_number_formats.py
```

The search calls `get_evaluate_func("sustainability_emissions_inventory", mode="train")`.
Only the train split is wired into the search.

## Notes

- `data/sustainability_emissions_inventory_train_notes.md`: annotation choices, flagged
  slots and metric details.
- `data/sustainability_emissions_inventory_test_notes.md`: test reference.
