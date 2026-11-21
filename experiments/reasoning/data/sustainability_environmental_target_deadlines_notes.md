# Environmental target deadlines — candidate map-reduce workload

Version 1.0, updated 2026-11-11: deterministic unnest and `reduce_key: topic`, with no output lineage or custom `validate` blocks. **Train40 reference and offline evaluator are implemented: 96 memberships from 31/40 reports. The first train40 baseline assessment is complete; see the training notes and saved comparison. The independent test100 reference is also prepared; see `sustainability_environmental_target_deadlines_test_notes.md`. No test experiments have been run.** This is a separate candidate, not a relabeling of the reporting-framework benchmark.

## Question and output

Which environmental outcome targets does each report set, and what are their deadline years? Group the extracted targets by topic; retain each report ID and deadline inside its topic group.

- Map: `targets: [{topic, target_year}]`.
- Unnest: expand each target into a row with the report `id`, `topic` and `target_year`. This is deterministic and makes no model calls. Empty target lists produce no rows.
- Reduce: `reduce_key: topic`, producing one row per observed topic: `{topic, targets: [{report_id, target_year}]}`. DocETL supplies the topic key; the model returns only the target pairs. There are at most four reduce groups, with one baseline model call per observed topic (before any retries). Topics with no targets have no output row; an entirely empty input produces `[]`.
- Four fixed topics: `emissions`, `renewable_energy`, `water`, `waste`.
- No quote or count outputs. Same full-text, label-free 40-report input, Gemini 3.5 Flash Lite default, temperature 0, cache bypass, and two semantic operators (map and reduce), with a deterministic unnest between them.

This changes the information request from identifying three framework memberships to associating many environmental targets with their dates. Topic-only grouping keeps all dates: Fresenius contributes both `{report_id: "6733", target_year: 2030}` and `{report_id: "6733", target_year: 2040}` to the same emissions group. Duplicate report/year pairs within a topic are removed. It introduces retrieval and relationship-extraction work while keeping a small schema. A harder baseline is a hypothesis, not a measured result. The existing framework workload still tests cost reduction at high accuracy.

## Fixed annotation rules

Follow the YAML prompt. Count environmental outcome targets with explicit numbers or all/none quantifiers, and named end states: net zero, carbon neutrality/negativity, water positive and zero waste. Targets may concern the reporting organization's operations, products or supply chain; individual-site and subsidiary targets also qualify when they concern its own business. Product/packaging recyclability and recycled-content targets belong to waste. Energy-efficiency targets without a renewable-energy goal do not belong to renewable_energy. Company-stated investment-portfolio/financed-emissions targets count; goals made only by investee companies do not.

Include explicit interim milestones and targets described as achieved. A historical actual result alone does not qualify. Exclude explicitly withdrawn or replaced targets, other organizations' goals, national/scenario dates, and deadlines merely to develop a policy/strategy. A general goal like “improve water stewardship” is not a quantified outcome or one of the named end states.

Only explicit target deadlines qualify. Do not borrow a date from an adjacent target, reporting period, baseline or announcement. A 3% annual reduction without a stated ending year has no eligible deadline. For a stated multi-year target period use its ending year. Split a shared deadline across each eligible topic and deduplicate repeated `(topic, target_year)` pairs within a report. No deadline inference from the report's publication year.

## Source-verified examples

These illustrate passages, not the complete target sets for these reports:

| Report | Relevant statement | Eligible pairs from that passage |
| --- | --- | --- |
| Fresenius, 6733 | Climate neutral by 2040; 50% Scope 1+2 reduction by 2030 compared with 2020 | emissions–2030; emissions–2040 |
| Microsoft, 6615 | In 2020, committed to carbon negative, water positive and zero waste, all by 2030 | emissions–2030; water–2030; waste–2030 |
| Corning, 3309 | Increase renewable-energy use 400% by 2030 from a 2018 baseline | renewable_energy–2030 |
| Corning, 3309 | Enhance water/waste strategies by 2025 | Neither strategy-development deadline qualifies |

The adjacent examples JSON stores exact source excerpts, hashes and zero-based, end-exclusive offsets. Its expected pairs are explicitly excerpt-local; it must not be used as report-level gold.

A broad goal/topic/year keyword screen found candidate passages in 38/40 training reports. This is only a retrieval screen; it includes irrelevant dates, generic goals and strategy deadlines. The completed source review found eligible dated targets in **31/40 reports**, totaling **96 unique memberships**; see `sustainability_environmental_target_deadlines_train_notes.md` for evidence, boundary decisions and evaluation commands. No test100 documents were consulted for this design.

## Rewrite opportunities and evaluation

- Data decomposition/retrieval: recover targets scattered across strategy sections, topic sections and progress tables. Preserve enough neighboring context to attach dates correctly.
- Task decomposition: extract candidate goals first, then classify their topics and distinguish deadline, baseline and reporting dates. More intermediate fields can support a rewrite without changing the final small schema.
- Context compression: retain goal/date relationships, shared deadlines, negation and replacement statements. A narrow independent chunk may lose these, so improvement is not guaranteed.
- Reduce rewrites: union/deduplicate pairs within each topic hierarchically or replace that collection with code. DocETL already performs the grouping by topic before the model calls. This can reduce aggregation cost/errors; most accuracy improvement must come from map.

The complete train40 reference follows these fixed rules, with source quotes/ranges only in the audit. Primary quality is exact **membership micro-F1 over `(report_id, topic, target_year)` triples from the final reduce output**: `2TP/(2TP+FP+FN)`. Read the topic from each result row’s `topic` key and the report ID/year from each entry in its `targets` list. Output lineage is disabled; ignore any DocETL count metadata. Grouping by topic does not change the metric or discard dates. A wrong date or topic produces one extra and one missing triple; empty outputs earn no true-positive credit. Separately compare map memberships with final reduce memberships to diagnose aggregation mistakes. Measure cost separately. Do not reuse the three-framework evaluator or its 56-membership reference.

The first assessment ran the unchanged prompts on Gemini 3.1 Flash Lite and the requested Gemini 3.7 Flash endpoint. Raw provider responses show that the latter was served by Gemini 3.8 Flash. Membership micro-F1 was 62.73% and 94.18%, respectively; token-cost estimates were $0.5871 and $2.1826. Both reducers preserved the extracted membership sets. See the training notes and `experiments/reasoning/outputs/environmental_targets_baseline_20261111/comparison.json` for cost accounting, evaluation version and source-reviewed errors.

## Files

Relative to the repository root:

- `experiments/reasoning/pipelines/sustainability_environmental_target_deadlines.yaml`
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_examples.json`
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_notes.md`
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_notes.md` — full membership index, annotation review, flagged boundaries and commands
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt.json` — model-independent labels
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt_audit.json` — exact source evidence and exclusions
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt_review.json` — independent review/adjudication ledger
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_expected_reduce.json` — reference fixture, not model output
- `experiments/reasoning/data/sustainability_environmental_target_deadlines_test_notes.md` — test100 reference, evidence, review, configuration and offline evaluation commands
- `experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py` — offline evaluator and reference validator

The reporting-framework YAML, ground truth, evaluator and saved baseline results remain unchanged.
