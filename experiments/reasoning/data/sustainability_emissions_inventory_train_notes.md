# Emissions inventory: train40 reference and evaluation

The workload copies latest-period company inventory totals into two objects:
`scope_1: {number: string, span: string}` and `scope_2: {number: string, span: string}`.
Numbers retain units and scale. Both Scope 2 methods are kept when reported. No
addition, unit conversion, intensity-to-total calculation, or external lookup.

## Files (relative to the repository root)

- Pipeline: `experiments/reasoning/pipelines/sustainability_emissions_inventory.yaml`
- Label-free input: `experiments/reasoning/data/train/sustainability.json`
- Reference: `experiments/reasoning/data/sustainability_emissions_inventory_train_gt.json`
- Audit: `experiments/reasoning/data/sustainability_emissions_inventory_train_gt_audit.json`
- Evaluator: `experiments/reasoning/evaluation/sustainability_emissions_inventory.py`
- Tests: `experiments/reasoning/evaluation/tests/test_sustainability_emissions_inventory.py`

All 40 input IDs are retained: **34 nonempty scope slots, 46 empty slots**. Five
Scope 2 slots have two methods, giving **39 reference quantities** in total.
An empty slot means no usable value under this query, not zero emissions and not
necessarily that the original PDF lacks a value. The audit distinguishes missing,
combined-only, components-only, intensity-only, ambiguous and conflicting cases.

These are **agent-annotated draft labels, not independently human-validated gold**.
Initial annotation used the supplied JSON text before model predictions. Reference
v1.1/v1.2 reviews were prompted by saved baseline outputs, then checked against
the source text; no outside reports were used. Source hashes, exact character
offsets, decision notes, and accepted alternative spans are saved. Neither the
input nor the pipeline was changed.

All **13 originally flagged slots were reviewed** in v1.2. Eight were resolved
from the supplied text; **5 remain flagged**: TECO Scope 2, 3tentos Scope 2,
Howmet both scopes, and KBC Scope 2. Scores include a separate summary excluding
these five flags; the main score still covers all 40 reports. Clearing a flag
means source-based agent adjudication, not independent human validation.

Important choices:

- TECO and 3tentos have conflicting Scope 2 figures; return empty for that scope.
- Howmet's flattened chart loses the mapping between 0.37/0.43 and the two scope
  legend entries. Both slots are provisional abstentions, not guessed values.
- Group totals are accepted within the company's stated emissions-inventory
  boundary, including exclusions (Aramco, URW) and limited reported coverage
  (Clarion). Geographic components alone are not summed (Meiji). KBC Scope 1 uses
  the explicit summary-table total; its conflicting market-based Scope 2 is omitted. These boundary decisions should be reviewed before finalizing gold.
- IQVIA and News Corp use 2020 inventories despite 2021 report dates.
- `MT` in these reports means metric tons, not megatonnes. Aramco and Versalis
  explicitly use **million** tonnes; that scale must remain present.

## Run offline checks and evaluation

From the repository root:

```bash
# Validate the reference, source hashes and quote offsets. No model calls.
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  experiments/reasoning/evaluation/sustainability_emissions_inventory.py \
  --validate-reference

# Once model outputs exist, score the final DocETL JSON array.
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  experiments/reasoning/evaluation/sustainability_emissions_inventory.py \
  experiments/reasoning/outputs/sustainability_emissions_inventory_baseline.json \
  --method-name baseline \
  --output experiments/reasoning/outputs/sustainability_emissions_inventory_evaluation.json

# Offline regression tests; no experiments or API calls.
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest \
  experiments.reasoning.evaluation.tests.test_sustainability_emissions_inventory
```

The existing scorer registry and `get_evaluate_func` also accept workload key
`sustainability_emissions_inventory` (train split only). Do not use the original
`sustainability` classifier scorer for this extraction task.

## Metrics

Evaluator v1.2 uses **combined_score = 0.8 × number micro-F1 + 0.2 × joint micro-F1**
as search quality, with cost as a separate Pareto objective. Number F1 and
reference-overlap precision/recall remain reported diagnostics.
Source grounding and presence checks remain per-report diagnostics for error review,
without additional aggregate scores.

| Metric | Definition |
| --- | --- |
| **combined_score** (primary/search quality) | Fixed 80/20 weighted sum of number F1 and joint F1. |
| **joint_micro_f1** | A numerical TP counts only if its own scope span passes reference Jaccard >= 0.5. Use the same predicted/reference quantity denominators as number F1; a numerical TP with failing evidence becomes a joint FP and FN. Both methods in a Scope 2 field use that field’s overlap decision. |
| **number_micro_f1** | Each reported quantity is a target: Scope 1 has one, Scope 2 may have two. `2TP / (2TP + FP + FN)`, aggregated over all reports/scopes. Wrong values incur FP and FN; a missing Scope 2 method incurs FN. Empty slots do not inflate F1. |
| Reference overlap recall/precision | A span passes if its maximum **word-set Jaccard >= 0.5** against an accepted reference span passes. Recall denominator = 34 positive slots; precision denominator = predicted nonempty spans. Empty/empty earns no evidence credit. |

Number matching normalizes digit grouping, common unit spellings, Unicode and
method order; it preserves numerical precision, scale, CO2 versus CO2e, and
inequality/approximation qualifiers. “Estimated” is ignored for numeric scoring.
No unit conversion or fuzzy numeric tolerance is applied. A single known method
may be unlabeled, but an explicitly contradictory method fails. With two methods,
labels are required. Unsupported formats remain errors/FPs, not silently omitted.
A single comma followed by three digits is interpreted as a thousands separator,
consistent with these English references; unsupported locale/notation forms need
explicit review, not heuristic acceptance.

All reference IDs are evaluated, even when the pipeline filter removes a row;
missing rows become empty predictions and are listed separately. Duplicate or
unknown IDs, malformed nested output schemas, stale reference hashes, and invalid
offsets fail loudly. Extra top-level DocETL metadata is allowed.

The JSON result includes per-report predictions/reference values, parse errors,
counts, review flags and a pending-evidence-review list. A grounded passage that
fails Jaccard may be a valid alternative: review it before calling it wrong, and
add it to the audit's accepted spans if valid. Conversely a quoted passage can
have the wrong year/entity or fail to support the number. Neither grounding nor
Jaccard measures a hallucination rate. Cost must come from experiment logs; this
evaluator makes no model/network calls and does not invent cost estimates.

## Per-report reference inventory

See the audit JSON for exact source excerpts and decisions. `—` means an empty answer.

| ID | Company | Inventory period | Scope 1 | Scope 2 |
| --- | --- | --- | --- | --- |
| 6177 | TECO and TESEN | 2017 | 20,400.54 MT CO₂e | — |
| 7604 | Intertape Polymer Group | 2021 | 57,256 CO2E metric tons | 111,624 CO2E metric tons |
| 2566 | SYNLAB | 2021 | — | — |
| 4026 | 3tentos | 2021 | 27,560.98 tCO2eq | — |
| 6733 | Fresenius SE & Co. KGaA | 2022 | — | — |
| 8397 | Outokumpu | 2022 | — | — |
| 3383 | Onward Technologies | FY2021–22 | — | — |
| 4920 | Volvo Car Group | not stated | — | — |
| 6918 | Lafarge Africa | 2022 | — | — |
| 6194 | Unibail-Rodamco-Westfield | 2020 | 21,236 TCO2eq | Market-based: 24,367 TCO2eq; location-based: 120,946 TCO2eq |
| 3711 | EPL (formerly Essel Propack) | FY2020–21 | 7,555.00 TCO2e | 60,884.00 TCO2e |
| 9054 | Wells Fargo | 2020 | — | — |
| 8870 | Legal & General Investment Management | Q4 2020 | — | — |
| 4779 | Ammega | 2021 | — | — |
| 3246 | IQVIA | 2020 | 10,471 Metric Tons Equivalent | Market-based: 38,180 Metric Tons Equivalent |
| 6358 | Versalis | 2022 | 2.37 million tonnes of CO2eq. | 1.64 million tonnes of CO2eq. |
| 9324 | Nuuday | 2021 | — | — |
| 9872 | Schaeffler | 2021 | — | — |
| 5962 | Deloitte Italy Audit & Assurance | FY2021 | — | — |
| 3611 | Howmet Aerospace | 2020 | — | — |
| 8667 | News Corp | 2020 | 18,640 MT CO2e | 124,702 MT CO2e |
| 3678 | Nuance | 2020 | — | — |
| 5466 | HEINEKEN UK | 2013 | — | — |
| 7694 | RELX | December 2020–November 2021 | 5,226 tCO2e | Location-based: 43,445 tCO2e; market-based: 7,715 tCO2e |
| 428 | If P&C Insurance | 2022 | 65.9 tonnes CO2e | 1,112.8 tonnes CO2e |
| 6615 | Microsoft | FY22 | 139,413 Metric tons CO2e | Market-based: 288,029 Metric tons CO2e |
| 2711 | Meiji Holdings | FY2021 | — | — |
| 6877 | KBC Group | 1 October 2021–30 September 2022 | 21 596 tonnes CO2e | Location-based: 35 461 tonnes CO2e |
| 8576 | Clarion Partners | 2021 | 375,396 MTCO2e | 179,267 MTCO2e |
| 9948 | Associated British Foods | 2023 | — | — |
| 4546 | Nuuday | 2020 | 2,377 metric tons CO2e | Location-based: 1,615 metric tons CO2e; market-based: 3,182 metric tons CO2e |
| 8732 | Sun Life | 2022 | 15,046 tCO2e | Market-based: 10,920 tCO2e; location-based: 18,819 tCO2e |
| 7523 | EnPro | 2020 | — | — |
| 10046 | Aramco | 2022 | 55.7 million metric tons of CO2e | 16.1 million metric tons of CO2e |
| 8170 | DigitalBridge | 2021 | — | — |
| 2855 | Splunk | FY21 | Estimated 24 MTCO2e | Location-based: estimated 3,686 MTCO2e; market-based: estimated 2,703 MTCO2e |
| 3309 | Corning | 2019 (latest emissions data in this report) | — | — |
| 9378 | Nippon Express Group | 2021 | — | — |
| 3245 | Chunghwa Telecom | 2020 | 22,192.9316 t-CO2e | 768,128.0670 t-CO2e |
| 4922 | Volvo Group | 2020 | — | — |

## Reference revision 1.1 (2026-11-09)

Source reinspection during baseline error review found an omitted KBC Scope 1
summary total (21,596 tonnes CO2e) and conflicting market-based Scope 2 totals
(3,482 versus 3,483). Scope 1 is corrected; Scope 2 retains only the unconflicted
location-based value. The original reference and original scores are preserved in
`experiments/reasoning/outputs/emissions_baseline_20261109/`. Both saved model
outputs are rescored identically; no model calls are repeated. Other labels and
accepted evidence passages are unchanged.

## Reference revision 1.2 (2026-11-09)

Ten shorter or alternative excerpts across IPG, EPL, IQVIA, RELX, Clarion and
Splunk are now accepted, and used as the compact canonical GT spans. Original
long excerpts remain valid alternatives in the audit. Every new excerpt is an
exact contiguous substring with verified source offsets. Numeric totals remain
unchanged. IPG alone accepts the source's two spellings, “CO2 metric tons” and
“CO2E metric tons”, for the same 2021 scope totals; global unit normalization is
unchanged. All 13 prior flags have per-field decisions and source ranges in the
audit; five unresolved cases remain as described above.

The unchanged evaluator still uses maximum word-set Jaccard **>= 0.5** over the
accepted span list. It is lexical overlap, not a semantic-support or verbatimness
score. A short row missing year/unit/method context is not automatically a new
reference, nor is a stitched quote. Literal escaped-newline formatting in saved
outputs is not inserted into reference text or silently repaired in predictions.

Both original saved outputs were rescored with no model calls. Results and all
13 decisions are in `experiments/reasoning/outputs/emissions_baseline_20261109/README.md`;
exact snapshots are under `references/v1.2/`, and scores are
`evaluation_reference_v1_2.json` in each model directory. Older references and
scores are retained. These are post-review training diagnostics informed by the
same outputs, not a held-out estimate.

## Combined search quality — evaluator v1.2

The reference remains v1.2; only scoring changes. `combined_score` is exposed at
both the top level and in `metrics`; `joint_micro_f1` and aggregate/per-report joint
counts are also retained. Empty/empty quantities earn no credit. If an evaluated
subset has no predicted or reference quantities, both F1s and Q are undefined
(null), rather than perfect. Wrong numbers earn no evidence bonus. Source grounding
remains independent: passing lexical overlap does not prove semantic support.

MCTS, scorer dispatch, evaluation/Pareto reporting and plotting select
`combined_score` for `sustainability_emissions_inventory`. MCTS refuses to fall
back to numerical F1 when an old evaluator omits this key. Historical search
checkpoints with old scores must be rescored before continuing; no old checkpoints
were migrated or searches run in this update.

All three saved train outputs were rescored offline, preserving their original
outputs, costs, references and prior evaluations. Each model run has
`evaluation_v1_2_reference_v1_2.json`; the combined comparison and reproduction
script are in `outputs/emissions_quality_20261109/`. No model calls are required.
