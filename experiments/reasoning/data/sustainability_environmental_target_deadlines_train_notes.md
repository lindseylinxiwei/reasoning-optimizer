# Environmental target deadlines: train40 reference and evaluation

Frozen reference v1.0, 2026-11-11. Workload: `sustainability_environmental_target_deadlines`.

## Coverage and annotation

All **40** label-free training reports were read/searched under the existing YAML's four topic definitions. The reference contains **96 distinct (report ID, topic, target year) memberships** from **31 reports**; the other 9 have no eligible dated outcome targets. A report can contribute multiple years to multiple topics.

| Topic | Memberships |
| --- | ---: |
| `emissions` | 54 |
| `renewable_energy` | 14 |
| `water` | 7 |
| `waste` | 21 |

Three annotators covered disjoint report batches, then rotated for a second source review of every report. The parent adjudicated proposed changes and checked hard negatives. A final boundary review revisited all provisional positive labels and the flagged exclusions. This review recovered targets missed in the first pass and removed date associations not supported by the prompt. No evaluated model outputs or test100 reports were used to build this reference.

The audit stores source text SHA-256 hashes and exact quotations with zero-based, end-exclusive Unicode character offsets for each accepted pair. It also records reasons and passages for important exclusions. A separate review ledger preserves the independent second pass and final adjudications. Programmatic checks verify every stored excerpt against the original text, all 40 IDs, the frozen source/GT hashes, all four reviewed topics per report, and GT/audit agreement. These checks establish integrity; semantic correctness depends on the documented source review, not on the checks alone. This is an agent-reviewed reference, not human-certified gold.

The unchanged prompt permits company operations, products, supply-chain and investment-portfolio outcomes. Consequently, explicit quantified renewable-fuel capacity and renewable investment milestones can qualify; there is no added requirement that renewable capacity be commissioned. A quantified water-reuse project with a stated implementation year can qualify. An explicitly dated company roadmap milestone can qualify. A performance/achievement year alone cannot date an otherwise undated goal. Shared target-table headers can supply a deadline; a strategy name or a neighboring outcome's date cannot.

There are **0 provisional accepted memberships** and **13 flagged exclusion decisions**. The remaining flags identify interpretation-sensitive boundaries; their exact reasons and sources remain visible below and in the audit. The evaluator returns both the full-reference score and a sensitivity score that ignores flagged memberships. If a model's apparent error falls on a flagged decision, inspect that sensitivity result before claiming a quality improvement.

## Metric

The search quality score is **`membership_micro_f1`**, computed from final reduce output:

`F1 = 2TP / (2TP + FP + FN)`

A match requires the exact `(report_id, topic, target_year)` triple. Read `topic` from the outer reduce row and ID/year from its `targets` entries. A wrong year or topic creates one FP and one FN. Different valid years for one report remain separate targets. Ordering does not matter; empty reports provide no true-positive credit. Missing topic groups are valid output structure, but any omitted gold targets are false negatives. All-empty predictions on this nonempty reference score 0.

The evaluator also returns precision/recall, per-topic and per-report missing/extra memberships, and `excluding_review_flagged_memberships` as a sensitivity check. The sensitivity check removes the flagged exact triples from both predictions and reference, rather than treating uncertain exclusions as definitely false. It does not replace the primary search metric.

With `--map-results`, the evaluator separately scores the map checkpoint and lists memberships added or dropped by reduce. It always uses the final reduce result for primary quality. No span matching, lineage, report-count accuracy, or LLM judging is used. Cost is a separate execution-ledger measurement. Evaluator v1.1 scores unknown nonempty string topics/report IDs as false positives. Duplicate memberships and repeated topic groups form a set union and are reported diagnostically. Malformed shapes, missing fields and incorrect types still fail explicitly. Ground-truth validation remains strict. Four-digit integer years and string report IDs follow the YAML contract.

## Files and commands

All paths below are relative to the repository root:

- Pipeline: `experiments/reasoning/pipelines/sustainability_environmental_target_deadlines.yaml`
- Model input: `experiments/reasoning/data/train/sustainability.json`
- GT: `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt.json`
- Evidence and exclusions: `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt_audit.json`
- Review ledger: `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt_review.json`
- Derived expected reduce output: `experiments/reasoning/data/sustainability_environmental_target_deadlines_train_expected_reduce.json` (reference fixture, **not a model run**)
- Evaluator: `experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py`
- Tests: `experiments/reasoning/evaluation/tests/test_sustainability_environmental_target_deadlines.py` and `test_environmental_target_deadlines_dispatch.py`

Verify the installed reference without running a model:

```sh
.venv/bin/python experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py --validate-reference
```

Evaluate saved final output (replace `/absolute/path/model-output.json`):

```sh
.venv/bin/python experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py   /absolute/path/model-output.json   --method-name baseline   --output /absolute/path/evaluation.json
```

Optionally append `--map-results /absolute/path/map-checkpoint.json`; this must contain one row per emitted report with `id` and `targets`, before unnest. Other fields such as report text are ignored. Missing map rows are diagnosed as missing outputs.

The scorer registry, train dispatcher, MCTS quality mapping and Pareto/reporting mappings use `membership_micro_f1`. The separate test100 reference is now prepared; see `sustainability_environmental_target_deadlines_test_notes.md` for files and explicit evaluation commands. Test-mode search dispatch remains disabled, and the baseline runner still assumes train40; those execution paths were not changed during reference preparation. The reference and audit are evaluator inputs only; they are not injected into the YAML or model input. The pipeline still has no output lineage or custom `validate` blocks.

No baseline models or optimization experiments were run while preparing these files. The expected-output self-check must score 1.0, but that is a test of evaluator wiring, not measured model performance or proof of annotation correctness.

## First baseline assessment — 2026-11-11

| Requested endpoint | Actual served model | Token-cost estimate | Membership F1 | TP / FP / FN | F1 ignoring flagged pairs |
| --- | --- | ---: | ---: | --- | ---: |
| Gemini 3.1 Flash Lite | Gemini 3.1 Flash Lite | $0.5871 | 62.73% | 69 / 55 / 27 | 63.89% |
| Gemini 3.7 Flash | Gemini 3.8 Flash | $2.1826 | 94.18% | 89 / 4 / 7 | 95.70% |

All 40 reports were extracted once per endpoint with the original prompts and frozen reference. Actual identity comes from raw provider `modelVersion`, not LiteLLM's requested-model field. Costs include map and reduce, use measured input/output/thinking/cache usage and verified standard paid-tier rates, and are estimates rather than invoices. Total estimated cost: $2.7697.

Lite emitted two out-of-scope topics. The initial runner rejected them before reduction; the corrected runner reused its exact saved map checkpoint and completed six topic reductions without repeating a map call. Evaluator 1.1 counts those unknown labels as false positives, with no relabeling or dropping. Both models were evaluated with 1.1. Both reducers preserved all distinct map memberships; Lite's 13 repeated intermediate entries were deduplicated. The reference, source and semantic prompts were not changed in response to these outputs.

Lite's main errors were missed milestones, misassociated deadlines and out-of-topic goals. Verified examples: missing Fresenius emissions 2040; copying SDG 2030 dates instead of RELX's company target years; treating Nuance cloud migration in 2024 as an emissions target. Flash missed seven targets, including Meiji emissions 2040 and Microsoft's water-reuse project in 2023. Its one unflagged extra was Microsoft renewable energy 2030 (the passage specifies carbon-free energy); its other three extras are the previously flagged LGIM 2030/2050 and ABF waste 2030 cases. Source review found no definite new GT correction.

Artifacts: `experiments/reasoning/outputs/environmental_targets_baseline_20261111/comparison.json`, with final outputs, evaluation files, raw usage ledgers, immutable references and source-reviewed error reports alongside it. The completed Lite artifacts are in `gemini-3.1-flash-lite-complete/`; the earlier `gemini-3.1-flash-lite/` preserves the initial map-only attempt. Flash artifacts are in `gemini-3.7-flash/`. Official comparison scores use each directory's `evaluation_v1.1.json`. The corrected runner is `experiments/reasoning/run_environmental_target_baselines.py`; use `--model`, `--pricing-json` and a fresh `--output-dir` to reproduce. No extraction calls were repeated during the harness/scoring correction.

## Complete train40 membership index

A dash means no eligible deadline for that topic under the fixed rules. See the audit for exact supporting passages and exclusion reasons.

| Report ID | Company | Emissions | Renewable energy | Water | Waste |
| --- | --- | --- | --- | --- | --- |
| 6177 | TECO and TESEN | 2020 | 2020 | — | 2018 |
| 7604 | Intertape Polymer Group | 2030; 2040 | 2030 | 2030 | 2025; 2030 |
| 2566 | SYNLAB | 2025 | — | — | — |
| 4026 | 3tentos | — | 2023 | 2022 | — |
| 6733 | Fresenius SE & Co. KGaA | 2030; 2040 | — | — | — |
| 8397 | Outokumpu | 2022; 2025; 2030; 2050 | — | — | 2022; 2023 |
| 3383 | Onward Technologies | — | — | — | — |
| 4920 | Volvo Car Group | — | — | — | — |
| 6918 | Lafarge Africa | 2030; 2050 | — | — | — |
| 6194 | Unibail-Rodamco-Westfield | 2030 | 2021; 2025 | — | 2019; 2020; 2025; 2030 |
| 3711 | EPL (formerly Essel Propack) | 2025 | — | — | 2025 |
| 9054 | Wells Fargo | 2050 | — | — | — |
| 8870 | Legal & General Investment Management | — | — | — | — |
| 4779 | Ammega | — | — | — | — |
| 3246 | IQVIA | — | — | — | 2021 |
| 6358 | Versalis | 2025; 2035; 2050 | — | — | — |
| 9324 | Nuuday | 2030 | — | — | — |
| 9872 | Schaeffler | — | — | — | — |
| 5962 | Deloitte Italy Audit & Assurance | 2030 | — | — | — |
| 3611 | Howmet Aerospace | — | — | — | — |
| 8667 | News Corp | 2022; 2030; 2050 | — | — | 2025 |
| 3678 | Nuance | — | — | — | — |
| 5466 | HEINEKEN UK | 2015; 2020 | — | 2015; 2020 | — |
| 7694 | RELX | 2021; 2025; 2030; 2040 | 2021; 2025 | — | 2025 |
| 428 | If P&C Insurance | — | — | — | 2023 |
| 6615 | Microsoft | 2030; 2050 | 2025 | 2023; 2030 | 2025; 2030 |
| 2711 | Meiji Holdings | 2030; 2040; 2050 | 2030; 2050 | 2030 | 2023; 2025; 2030 |
| 6877 | KBC Group | 2021; 2030; 2050 | 2030 | — | — |
| 8576 | Clarion Partners | 2050 | — | — | — |
| 9948 | Associated British Foods | 2030 | — | — | — |
| 4546 | Nuuday | 2023; 2028 | — | — | — |
| 8732 | Sun Life | 2021; 2030; 2050 | — | — | — |
| 7523 | EnPro | — | — | — | — |
| 10046 | Aramco | 2030; 2035; 2050 | 2030 | — | — |
| 8170 | DigitalBridge | 2026; 2030; 2050 | — | — | — |
| 2855 | Splunk | 2050 | — | — | — |
| 3309 | Corning | — | 2030 | — | — |
| 9378 | Nippon Express Group | 2023 | — | — | 2030 |
| 3245 | Chunghwa Telecom | 2023; 2030 | 2023 | — | 2030 |
| 4922 | Volvo Group | — | — | — | — |

## Remaining flagged decisions

These do not hide provisional labels inside the reference. They expose the particular exclusions on which a broader reading could change a score. The full review history also records resolved cases.

| Report | Topic / candidate year | Reference decision | Reason |
| --- | --- | --- | --- |
| 2566 — SYNLAB | waste / 2025 | Exclude | Re-read the goal table and UK supplier roundtable paragraph. The dated waste-intensity goal specifies no numerical or all/none outcome. Zero waste to landfill is a qualifying end state, but its sentence dates carbon neutrality by 2025 and does not clearly date the zero-waste goal. Retain exclusion and the deadline-scope flag. |
| 6194 — Unibail-Rodamco-Westfield | renewable_energy / 2030 | Exclude | Re-read the operations/carbon target section and energy-mix section. The Group explicitly supplies other renewable deadlines: fivefold installed capacity by 2025 and US 100% renewable electricity in 2021. The general 100% procurement clause lacks an explicit year. Better Places 2030 names a program spanning different deadlines and does not itself date every lever. Retain exclusion with the deadline-association flag. |
| 9054 — Wells Fargo | waste / 2020 | Exclude | Re-read the complete operational-efficiency section and introductory 2016–2020 strategy passage. The waste goal is unambiguously 50% reduction and explicitly replaces 65% diversion, but no deadline appears in the operational section, which describes goals set over the years. The introduction identifies a five-year strategy but also discusses newly announced 2030/2050 commitments. It does not expressly identify this replacement waste goal as part of the 2016–2020 set. Retain the unresolved exclusion rather than borrow the reporting-wide period. |
| 8870 — Legal & General Investment Management | emissions / 2050 | Exclude | Re-read the full Climate Impact Pledge and Continued Collaboration sections. LGIM makes net zero 2050 an engagement and voting focus, and the NZAM paragraph pledges to set decarbonisation goals with clients; neither explicitly commits its own portfolio to a dated outcome. The separately explicit net-zero 2050 annuity target belongs to Legal and General Retirement. Retain exclusion with the engagement-versus-portfolio-outcome boundary flag. |
| 8870 — Legal & General Investment Management | emissions / 2030 | Exclude | Re-read organizational attribution. The quantitative 50% annuity-carbon-intensity reduction by 2030 is expressly pledged by colleagues in Legal and General Retirement, while the reporting organization is LGIM. No separate LGIM adoption of this outcome was found. Retain exclusion; organizational-scope interpretation remains visible. |
| 6358 — Versalis | waste / 2025 | Exclude | Re-read the own-company pledge, the CPA/alliance section and European-level description. Versalis commits to numerical recycled-content/product outcomes but the pledge has no end year. The dated 10-million-tonne goal is explicitly European and aggregate; active contribution does not explicitly assign 2025 to Versalis' individual quantities. Retain the association flag and exclusion. |
| 6615 — Microsoft | emissions / 2025 | Exclude | Re-read all near-zero statements and the renewable commitment. In the potentially relevant sentence, by 2025 is attached to reaching 100% renewable energy. Near-zero direct emissions has no separate deadline or numerical reduction magnitude in that clause. The explicit carbon-negative and historical-removal targets remain 2030/2050. Retain exclusion with the grammatical-scope flag. |
| 6615 — Microsoft | water / 2050 | Exclude | Re-read both WRC passages. The only 2050 formulation is the coalition aim to reduce water stress, which has no numerical or named water-positive outcome. The separate Microsoft pledge to net-positive water impact is undated and does not explicitly attach that end state to 2050. Retain exclusion with the cross-passage-association flag. |
| 6615 — Microsoft | emissions / 2022 | Exclude | Re-read Carbon Table 1 and its labels. The passage explicitly describes an annual carbon-neutral commitment and FY22 procurement/retirement actions, but the chart distinguishes FY22 as current year and FY30 as target year for carbon negativity. It does not explicitly name 2022 as the deadline of the annual-neutrality goal. The annual-period interpretation remains plausible, so retain the flagged exclusion. |
| 9948 — Associated British Foods | waste / 2030 | Exclude | Re-read Primark's target and progress context. The quantified all-clothes outcome is a disjunction: recycled or sustainably sourced materials. It can be met through sustainably sourced virgin materials without any specified recycling, recycled-content or waste outcome. Retain the mixed-category exclusion and interpretation flag. |
| 8170 — DigitalBridge | renewable_energy / 2030 | Exclude | Re-read the complete net-zero diagram and its preceding commitment. The explicit 2030 deadline dates net-zero greenhouse-gas emissions. SOURCE 100% renewable energy is one of several levers under an undated achieving-net-zero diagram, not an independently dated renewable milestone. Retain the deadline-inheritance flag and exclusion. |
| 9378 — Nippon Express Group | emissions / 2050 | Exclude | Re-read the subsidiary ECO2 project description. The text explicitly attributes the 2050 neutrality aim to the EU Fit for 55 policy, then says the subsidiary project shares examples toward those policy targets. Whether that constitutes adoption as the subsidiary's own net-zero outcome is not explicit. Retain the flagged exclusion; no source-specific own commitment resolves it. |
| 9378 — Nippon Express Group | emissions / 2030 | Exclude | Re-read both the main-company target table and subsidiary ECO2 passage. The main company expressly moved its old 2030 emissions deadline to FY2023. The separate 55%/2030 goal is attributed to EU Fit for 55; project alignment does not unequivocally establish a separate own-subsidiary target. Retain the flagged exclusion. |
