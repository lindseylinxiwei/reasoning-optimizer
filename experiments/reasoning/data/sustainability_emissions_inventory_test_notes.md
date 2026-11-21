# Emissions inventory: test100 reference

Prepared 2026-11-10 using the train40 v1.2 annotation rules. **No test model runs or experiments were performed.** These are agent-annotated draft labels, not independently human-validated gold.

## Contents

All 100 original test IDs and document texts are retained, in their original order. The model input contains only `id` and `tot_text_raw`; classification labels and reference answers are separate. IDs do not overlap train40. The input is identical in content to the existing assurance test input.

- 57 reports have at least one usable value; 43 have neither.
- 108 nonempty scope fields and 92 empty fields.
- 121 numerical targets, because 13 Scope 2 fields contain both accounting methods.
- 20 scope fields across 12 reports retain review flags. Main evaluation includes them; the evaluator also reports results excluding flagged fields.

Empty means no usable answer under the extraction rules in the supplied JSON, not zero emissions or proof that the original PDF lacks a figure.

## Files

Paths relative to the repository root:

| Artifact | Path |
| --- | --- |
| Label-free test input | `experiments/reasoning/data/test/sustainability_emissions_inventory.json` |
| Ground truth | `experiments/reasoning/data/sustainability_emissions_inventory_test_gt.json` |
| Source audit and accepted spans | `experiments/reasoning/data/sustainability_emissions_inventory_test_gt_audit.json` |
| Test baseline YAML, not executed | `experiments/reasoning/pipelines/sustainability_emissions_inventory_test.yaml` |
| Offline verification record | `experiments/reasoning/data/sustainability_emissions_inventory_test_validation.json` |
| Evaluator | `experiments/reasoning/evaluation/sustainability_emissions_inventory.py` |

The test YAML preserves the train baseline's prompts, operations, model and settings; only input/output paths change. It references no ground truth. The existing `run_emissions_baselines.py` is train40-specific; do not pass this test set through that runner without adapting its size/split checks. Search scoring defaults remain on train40.

## Annotation rules and provenance

Each scope is `{number: string, span: string}`. Copy the latest completed reporting period's company/group inventory total with its original unit, scale and qualifiers. Keep both Scope 2 methods when present. Do not calculate sums, convert units, use older periods, invent missing zeroes, or extract intensities, targets, offsets, avoided emissions, combined Scope 1+2 totals or subsidiary/site components.

As in training, accept reported inventory boundaries with disclosed exclusions or limited coverage; flag boundary-sensitive cases. Omit unresolved conflicts and unrecoverable table mappings. Keep literal numerical zero when explicitly reported. A verbal “no emissions” without a copyable value/unit does not become an invented numerical observation.

Annotations used only the supplied JSON text, with scope/emissions searches, inventory and GRI/SASB table inspection, and a source-only second pass. No external reports or test model predictions were used. The audit records per-document decisions, positive spans, relevant negative/ambiguous excerpts, character offsets, source hashes and explicit numeric aliases. This is one agent's review, not independent adjudication.

A second pass recovered NTT DATA's consolidated totals, Williams-Sonoma's separate appendix totals, U.S. Steel's SASB Scope 1 total, and Lamb Weston/Meijer's recoverable Scope 1 series. Narrower certification tables, combined totals and adjacent graph axes are not substitutes for the consolidated values.

Some flattened tables separate headers, year columns and values by substantial text. Their canonical evidence therefore remains long. Accepted alternatives are finite; a valid unseen short quote may still fail lexical overlap and require source-based review. Do not assume low overlap means hallucination.

## Evaluation and offline validation

Quality is unchanged: **Q = 0.8 × number micro-F1 + 0.2 × joint micro-F1**. A joint numerical TP also needs its scope's reference word-set Jaccard **>= 0.5**. Number F1 and reference-overlap diagnostics remain available. No metric is measured for test models yet.

Evaluator v1.3 adds Indian digit grouping, kiloton/kt/mln/millions/000s scales, and printed unit variants. Case-sensitive `Mt` means million tonnes; `MT` remains metric tons. Bare tonnes remain distinct from tonnes CO2e, and CO2 remains distinct from CO2e. It does not convert numeric units or allow fuzzy numeric matching. Seaway7's printed dot grouping has an explicit document-specific alias and review flag; dot decimals are not globally reinterpreted. Four saved train outputs have identical aggregate metrics under v1.2 and v1.3; originals and prior results are unchanged.

From the repository root, this validates labels and offsets **without model calls**:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  experiments/reasoning/evaluation/sustainability_emissions_inventory.py \
  --ground-truth experiments/reasoning/data/sustainability_emissions_inventory_test_gt.json \
  --source experiments/reasoning/data/test/sustainability_emissions_inventory.json \
  --validate-reference
```

When test outputs are available, evaluate them explicitly against the test reference:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  experiments/reasoning/evaluation/sustainability_emissions_inventory.py \
  experiments/reasoning/outputs/sustainability_emissions_inventory_test_baseline.json \
  --ground-truth experiments/reasoning/data/sustainability_emissions_inventory_test_gt.json \
  --source experiments/reasoning/data/test/sustainability_emissions_inventory.json \
  --method-name test_baseline \
  --output experiments/reasoning/outputs/sustainability_emissions_inventory_test_evaluation.json
```

The audit path is inferred from the ground-truth filename. Offline verification passed 64 tests, source/GT hash and quote-offset checks, a reference self-check, and saved-training-output parser regressions. The self-check establishes format/scoring consistency, not annotation accuracy. Keep test labels out of prompt tuning and search.

## Fields requiring review

- **9455 — Munich Re (scope_1, scope_2)**: The latest-year numeric column is encoded as CID glyphs; surviving 45,730 / 31,713 / 68,237 columns are earlier periods. Do not substitute older figures or reconstruct corrupted digits.
- **5281 — NSI NV (scope_1, scope_2)**: Absolute 2020 column, not like-for-like. Copy the stated annual tonnes CO2e unit literally; implausibly large magnitudes may reflect a source unit typo (kg vs tonnes), so flag without converting.
- **4209 — Life Healthcare (scope_1, scope_2)**: Use environmental KPI totals within the report-defined Southern Africa inventory boundary; Scope 2 excludes Life Nkanyisa. This limited coverage follows the training treatment of report-defined boundaries; flag geographic-boundary sensitivity.
- **2610 — Chevron (scope_2)**: Scope 1 is 53 million tonnes CO2e for both equity and operated inventories. Scope 2 is 4 (equity) versus 1 (operated) million tonnes; both legitimate company inventory bases but query does not select an ownership basis. Abstain for ambiguous Scope 2 and flag; do not treat either as an arithmetic conflict.
- **6226 — SCG Chemicals Public Company Limited (scope_2)**: Explicit overall Scope 2 total 0.72. The 0.62 Market Base and 0.10 Location Base rows are additive inventory components, not alternative company-wide totals; retain reported total rather than invent two company totals. Flag this unusual mixed-method presentation.
- **2050 — Epson (scope_1, scope_2)**: Use detailed FY2020 totals, not rounded thousand-tonne summary. OCR renders CO2e as COze/COve and drops the t in rows; total-row unit and GHG equivalence note identify t-CO2e. Flag OCR unit recovery for human review.
- **4021 — Neapco (scope_2)**: Scope 1 agrees across summary and regional table. Scope 2 conflicts: summary/chart 41,525 versus regional-total row 41,526. No correction identified; abstain as in training KBC conflict rule.
- **5781 — Howden Group (scope_1, scope_2)**: Use UK SECR inventory, the only completed stated boundary while global inventory is being assembled. Appendix gives more precise Scope 2 1377.78; accept local rounding alias. Flag geographic-boundary sensitivity; Scope 1 appendix gives components only.
- **3003 — JD Irving, Limited (scope_1, scope_2)**: Explicit aggregate totals within Forest Supply Chain report boundary, not sums of divisions. Retain limited reporting boundary and flag possible company-wide eligibility sensitivity.
- **7014 — Lamb Weston / Meijer (scope_1, scope_2)**: Flattened multi-chart layout interleaves savings axes and emissions stacks. 134,396 and zeros are visible but mapping all scope/year values cannot be established confidently; do not guess chart mapping or infer zero from renewable procurement. Second review: the Scope 1 series has four values (172,960 / 157,088 / 146,436 / 134,396) aligned with FY2008 / FY2018 / FY2019 / FY2020; retain latest 134,396. Scope 2 has only three distinguishable values plus interleaved zero axis labels, so its FY2020 value remains unresolved in supplied text.
- **653 — Mitsubishi Electric (scope_1, scope_2)**: The value-chain table is interleaved with water data; Scope 1 272 is visible but its unit header is absent; Scope 2 current-year columns are missing. Do not infer thousand-tonne scale from outside the text or use older chart years.
- **5605 — Seaway7 (scope_1)**: Table uses dots as thousands separators (216.836 = 216836), consistent with vessel fuel/CO2 magnitudes and other grouped counts. Preserve source notation with explicit document-specific conventional-grouping alias. Do not substitute CO2-only 213.795 for Scope 1 CO2e.

## Per-report inventory

| ID | Company | Period | Scope 1 | Scope 2 |
| --- | --- | --- | --- | --- |
| 9455 | Munich Re | 2019 (latest column corrupted) | — | — |
| 5281 | NSI NV | 2020 | 2,284,528 tonnes CO2e | 1,589,478 tonnes CO2e |
| 6815 | Hiperbaric | 2021 | — | — |
| 4692 | ThyssenKrup AG | 2008/2009 | — | — |
| 3523 | Thrive Home Builders | 2021 | — | — |
| 4209 | Life Healthcare | 2022 | 7 951 Tonnes CO2e | 138 045 Tonnes CO2e |
| 7967 | Swis Re | 2022 | — | — |
| 8842 | Domino's | 2019 | 140,671 MT CO2eq | Location-based: 46,463 MT CO2eq |
| 6948 | Meser | 2020 | 220,600 metric tons of CO2e | 4.51 million metric tons CO2e |
| 6151 | Credit Suisse | not applicable | — | — |
| 4493 | Trex | 2020 | — | — |
| 2610 | Chevron | 2022 | 53 million tonnes CO₂e | — |
| 2981 | Zignago Vetro | 2021 | — | — |
| 5539 | Vonovia | 2021 | — | — |
| 3323 | National Bank of Canada | 2022 | — | — |
| 6396 | Convenience Retail Asia Limited | 2019 | 5,898 tonnes of CO2-e | 38,353 tonnes of CO2-e |
| 6225 | Osaka Organic Chemical Industry Ltd. | FY2021 | — | — |
| 6740 | Givaudan | Q4 2020–Q3 2021 | 139,608 tonnes | 31,090 tonnes |
| 5636 | Melrose Industries PLC | 2021 | 168,315 tonnes CO2e | Location-based: 555,045 tonnes CO2e |
| 8583 | ENGIE | 2021 | 37.5 Mt CO2 eq | 1.9 Mt CO2 eq |
| 6672 | Electrolux Profesional | 2021 | 1.7 Metric kiloton CO2eq | 1.7 Metric kiloton CO2eq |
| 5388 | Enel | 2021 | 11.745 mln tons CO2-eq | 2,834 tons CO2-eq |
| 3820 | Lucky Core Industries Limited | FY2022–23 | 1,036,297 te CO2 | 3,491 te CO2 |
| 4720 | MN | 2015 | — | — |
| 1070 | Northvolt | 2022 | — | — |
| 3773 | Chart Industries Inc. | 2021 | — | — |
| 3251 | Telekom Srbija Group | 2022 | — | — |
| 7675 | AGCO | 2020 | — | — |
| 5733 | GIP ATLAS Holdings Ltd | 2022 | — | — |
| 9017 | Bionics Institute | not stated | — | — |
| 4003 | Bolton Group | 2020 | — | — |
| 4167 | TELUS | 2021 | 51,175 tonnes CO2e | Market-based: 204,698 tonnes CO2e |
| 3432 | Tata Chemicals Limited | FY2021–22 | 22,95,431 Metric tonnes of CO2 equivalent | 17,687 Metric tonnes of CO2 equivalent |
| 9969 | Ferero Group | FY2020/21 | 477,071 tCO2eq | Market-based: 88,599 tCO2eq; Location-based: 305,683 tCO2eq |
| 8370 | UPL | FY2020–21 | — | — |
| 7846 | Siemens | FY2019 | 768 thousand metric tons of CO2 equivalents | Market-based: 512 thousand metric tons of CO2 equivalents |
| 8536 | TPG | 2020 | — | — |
| 6226 | SCG Chemicals Public Company Limited | 2022 | 2.89 Million Ton CO2e | 0.72 Million Ton CO2e |
| 9101 | Nestlé | 2019 | 3.3 million tonnes CO2eq | 2.3 million tonnes CO2eq |
| 3806 | Alba | 2022 | 12,683,293 metric tonnes of CO2 equivalent | 217,397 metric tonnes of CO2 equivalent |
| 9599 | Julius Baer Group | 2020 | 1,957 tCO2e | Market-based: 3,962 tCO2e; Location-based: 5,145 tCO2e |
| 8830 | PB Group Berhad | 2022 | — | — |
| 5626 | Rufer | 2021 | — | — |
| 9330 | Tele2 | 2019 | 4,406 Tons CO2-eq | Market-based: 92,493 Tons CO2-eq |
| 5966 | Barila | 2018 | — | — |
| 8564 | Williams-Sonoma | 2020 | 12,906 MT | 64,199 MT |
| 9660 | Stelantis NV | 2020 | — | — |
| 6932 | Legal & General Group Plc | not applicable | — | — |
| 6863 | Intesa Sanpaolo | 2022 | — | — |
| 3896 | Grape King Bio | 2021 | 3,862.04 tCO2e | 14,829.39 tCO2e |
| 3700 | Grape King Bio | not stated | — | — |
| 9277 | PowerGrid | FY2020–21 | 93727 tCO2e | — |
| 2050 | Epson | FY2020 | 124,929 t-CO2e | 345,151 t-CO2e |
| 4021 | Neapco | 2021 | 8,258 metric tons CO2e | — |
| 5781 | Howden Group | 2022 | 512 tonnes CO2 equivalents | 1378 tonnes CO2 equivalents |
| 7526 | FinDreams Battery | 2022 | 325650.6 Ton CO2 equivalent | 2919206.7 Ton CO2 equivalent |
| 3318 | Li & Fung Limited | FY2022 | 848.40 tCO2e | Location-based: 5,416.68 tCO2e; Market-based: 5,152.58 tCO2e |
| 7956 | Veolia Environnement | 2021 | — | — |
| 7103 | GBL | 2020 | 0.11 kt CO2e | 0.04 kt CO2e |
| 7109 | T. Rowe Price | 2022 | — | — |
| 3487 | PotlatchDeltic | 2021 | 35,000 metric ton CO₂e | Market-based: 53,000 metric ton CO₂e; Location-based: 53,000 metric ton CO₂e |
| 6517 | Pan American Silver | 2020 | 274,522 Tonnes CO2eq | Market-based: 111,895 Tonnes CO2eq |
| 3934 | Celestica | 2020 | 8,925 METRIC TONNES CO2E | Location-based: 140,762 METRIC TONNES CO2E; Market-based: 52,687 METRIC TONNES CO2E |
| 4496 | Dow | 2020 | 28.2 millions of metric tons CO2e | Market-based: 6.56 millions of metric tons CO2e; Location-based: 4.9 millions of metric tons CO2e |
| 2929 | bioMerieux | 2020 | — | — |
| 7329 | Sri Trang Group | 2022 | 44,160 tCO2e | 124,812 tCO2e |
| 3003 | JD Irving, Limited | 2021 | 453,067 t CO2e | Location-based: 585,656 t CO2e |
| 7505 | U.S. Steel | 2021 | 29 million metric tons | — |
| 3289 | Hilton | 2021 | 415,034 MT CO2e | Location-based: 1,778,303 MT CO2e; Market-based: 1,762,174 MT CO2e |
| 9114 | Arconic | 2021 | 0.96 Million MT CO2e | 0.72 Million MT CO2e |
| 7014 | Lamb Weston / Meijer | FY2020 | 134,396 Tonne CO2-eq | — |
| 7919 | Cardinal Health | FY2021 | — | — |
| 6539 | Beach Energy Limited | FY2023 | — | — |
| 4645 | Tesco PLC | 2019/20 | 1,252,038 tonnes of CO2e | Market-based: 916,616 tonnes of CO2e; Location-based: 1,597,144 tonnes of CO2e |
| 653 | Mitsubishi Electric | FY2023 | — | — |
| 5980 | Diageo | not applicable | — | — |
| 5963 | Conexia | 2022 | — | — |
| 4595 | NT DATA Corporation | FY2021 | 9,613 t-CO₂e | Location-based: 165,748 t-CO₂e; market-based: 130,066 t-CO₂e |
| 3290 | Acea Group | 2015 | — | 418,799 t CO2 |
| 6908 | LafargeHolcim | 2020 | 110 Mt CO2 | 7 Mt CO2 |
| 8756 | JPMorgan Chase | not applicable | — | — |
| 7315 | Sartorius Group | 2020 | 15,277 t CO2eq | Location-based: 27,880 t CO2eq |
| 2667 | Prada Group | 2020 | 6,388 Ton CO2eq | Location-based: 53,280 Ton CO2eq; Market-based: 38,366 Ton CO2eq |
| 5819 | Hitachi Rail | FY2021 narrative / FY2022 table (1 Apr 2021–31 Mar 2022) | 17,274.16 tCO2e | 21,265.81 tCO2e |
| 8959 | Arch Capital Group Ltd. | 2021 | 1165 metric tonnes CO2e | Market-based: 5,001 metric tonnes CO2e |
| 7696 | Dominos | 2021 | Estimated 126,035 metric tons of CO2eq | Market-based: estimated 41,953 metric tons of CO2eq |
| 4986 | Diebold Nixdorf | 2022 | 64,593.4 metric tons CO2e | Location-based: 29,371.2 metric tons CO2e |
| 8892 | Experian | FY2023 | 2.8 000s tonnes CO2e | Market-based: 7.3 000s tonnes CO2e; Location-based: 18.4 000s tonnes CO2e |
| 4991 | PVH Corp | 2022 | 15,363 MT CO2e | Market-based: 31,626 MT CO2e; Location-based: 67,758 MT CO2e |
| 9792 | Renault Group | 2021 | — | — |
| 8491 | Shenzhen Mindray Bio medical Electronics Co., Ltd. | not applicable | — | — |
| 8986 | Fermenta Biotech Limited | 2020/21 | — | — |
| 3170 | Suma Equity | 2021 | — | — |
| 3876 | TJC | 2021/22 | — | — |
| 6832 | Imperial Brands PLC | 2021 | 95,987 Tonnes CO2e | Location-based: 143,990 Tonnes CO2e |
| 5577 | Sabelt | 2022 | 233 ton CO2e | Location-based: 222 ton CO2e; Market-based: 389 ton CO2e |
| 9019 | Sunova | 2020 | 845 Metric Tons CO2e | 10 Metric Tons CO2e |
| 5135 | MOMENI | 2020 | — | — |
| 9515 | Altice France | 2021 | 13,549 t. CO2 | 54,281 t. CO2 |
| 5605 | Seaway7 | 2022 | 216.836 CO2-e tonnes | 78 CO2-e tonnes |
