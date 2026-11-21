# Environmental target deadlines: test100 reference

Frozen reference v1.0, 2026-11-11. Workload `sustainability_environmental_target_deadlines` (Query 3).

## Coverage and rules

100 existing test reports, **296 distinct (report ID, topic, deadline year) memberships**; 75 reports with targets and 25 empty reports. Same prompt and annotation rules as train40. No model experiments were run.

| Topic | Memberships |
| --- | ---: |
| `emissions` | 142 |
| `renewable_energy` | 51 |
| `water` | 36 |
| `waste` | 67 |

Three agents annotated disjoint source batches. A different reviewer re-read/searched every report, and the parent adjudicated proposed changes and boundary cases. The audit records exact source quotations, offsets, hashes and exclusion reasons; the review ledger preserves both passes. This is an agent-reviewed reference, not human-certified gold. Integrity checks do not establish semantic completeness.

There are **14 flagged accepted memberships** and **28 flagged exclusion decisions**. Inspect the evaluator's `excluding_review_flagged_memberships` sensitivity score alongside the primary score when errors involve these boundaries. Detailed decisions are in the audit and table below.

Count quantified/all-none environmental outcomes with explicit deadlines, including historical achieved targets, interim milestones and own operational/product/supply-chain/portfolio commitments. Exclude explicitly replaced targets, actual performance dates alone, national/scenario/other-company goals, process-only commitments and undated annual rates. Use the end year of a stated target period. Do not infer renewable energy from carbon-free/fossil-free electricity. The test source alone defines available evidence; missing report sections were not supplemented externally.

The label-free input preserves all 100 IDs, text strings and order from `data/test/sustainability.json`, removing only company/category/activity metadata. Train40 and val10 have no overlapping IDs or exact text hashes with test100; this is not a near-duplicate or company-disjointness claim. Report 7329 contains carriage returns, which must be preserved for evidence offsets.

## Files

Paths relative to the repository root:

- Input: `experiments/reasoning/data/test/sustainability_environmental_target_deadlines.json`
- GT: `experiments/reasoning/data/sustainability_environmental_target_deadlines_test_gt.json`
- Evidence/exclusions: `experiments/reasoning/data/sustainability_environmental_target_deadlines_test_gt_audit.json`
- Review ledger: `experiments/reasoning/data/sustainability_environmental_target_deadlines_test_gt_review.json`
- Expected reduce fixture: `experiments/reasoning/data/sustainability_environmental_target_deadlines_test_expected_reduce.json` (**derived reference, not model output**)
- Validation: `experiments/reasoning/data/sustainability_environmental_target_deadlines_test_validation.json`
- YAML: `experiments/reasoning/pipelines/sustainability_environmental_target_deadlines_test.yaml`
- Evaluator: `experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py` (unchanged v1.1)

Test YAML changes only input/output paths, preserving all training operations, prompts and settings. It contains no GT fields, output lineage or `validate` blocks. The existing baseline runner and search dispatcher still assume train40; they were not adapted or invoked here. Test scoring works directly with the explicit paths below.

## Offline validation and evaluation

```sh
.venv/bin/python experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py --validate-reference \
  --ground-truth experiments/reasoning/data/sustainability_environmental_target_deadlines_test_gt.json \
  --source experiments/reasoning/data/test/sustainability_environmental_target_deadlines.json \
  --audit experiments/reasoning/data/sustainability_environmental_target_deadlines_test_gt_audit.json
```

To evaluate a future saved final reduce output, replace the placeholder path:

```sh
.venv/bin/python experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py /absolute/path/model-output.json \
  --ground-truth experiments/reasoning/data/sustainability_environmental_target_deadlines_test_gt.json \
  --source experiments/reasoning/data/test/sustainability_environmental_target_deadlines.json \
  --audit experiments/reasoning/data/sustainability_environmental_target_deadlines_test_gt_audit.json \
  --output /absolute/path/evaluation.json
```

Primary/search quality remains exact membership micro-F1: `2TP/(2TP+FP+FN)`. Optional `--map-results /absolute/path/map-checkpoint.json` diagnoses map versus reduce errors. Quotes are audit evidence only; no quote score or LLM judge is used. Cost comes from future execution ledgers. Expected reduce fixture scores 1.0 in the offline wiring check; this is not a model result.

## Complete membership index

| Report ID | Company | Emissions | Renewable energy | Water | Waste |
| --- | --- | --- | --- | --- | --- |
| 9455 | Munich Re | 2015; 2020; 2050 | 2020 | — | — |
| 5281 | NSI NV | 2035 | — | — | — |
| 6815 | Hiperbaric | — | 2023 | 2022 | 2022 |
| 4692 | ThyssenKrupp AG | — | — | — | — |
| 3523 | Thrive Home Builders | 2023 | — | — | — |
| 4209 | Life Healthcare | — | 2023; 2024 | — | — |
| 7967 | Swiss Re | 2024; 2030; 2050 | — | — | — |
| 8842 | Domino's | 2035; 2050 | — | — | — |
| 6948 | Messer | — | 2023 | — | — |
| 6151 | Credit Suisse | — | — | — | — |
| 4493 | Trex | — | — | 2021 | — |
| 2610 | Chevron | 2028; 2030; 2050 | 2030 | — | — |
| 2981 | Zignago Vetro | 2021; 2022; 2030 | 2021; 2022; 2030 | 2021; 2022; 2030 | 2021; 2022; 2030 |
| 5539 | Vonovia | — | — | — | — |
| 3323 | National Bank of Canada | 2015; 2025; 2030; 2050 | — | — | — |
| 6396 | Convenience Retail Asia Limited | — | — | — | — |
| 6225 | Osaka Organic Chemical Industry Ltd. | 2022; 2024; 2030; 2050 | — | 2024 | 2024 |
| 6740 | Givaudan | 2022; 2030; 2040; 2050 | 2025 | 2020; 2030 | 2030 |
| 5636 | Melrose Industries PLC | 2025; 2026; 2030; 2050 | 2025; 2030 | — | 2025; 2030 |
| 8583 | ENGIE | 2024; 2025; 2026; 2030; 2045 | 2021; 2022; 2023; 2025; 2026; 2030; 2050 | 2030 | 2026 |
| 6672 | Electrolux Professional | 2025; 2030 | — | 2025 | — |
| 5388 | Enel Russia PJSC | 2022; 2023; 2024; 2040 | 2022; 2023; 2024 | 2021; 2022; 2023; 2024 | 2022; 2023; 2024 |
| 3820 | Lucky Core Industries Limited | 2025; 2030 | — | 2025; 2030 | 2025; 2030 |
| 4720 | MN | — | — | — | — |
| 1070 | Northvolt | 2030 | — | — | 2023; 2024; 2030 |
| 3773 | Chart Industries Inc. | 2030; 2050 | — | — | — |
| 3251 | Telekom Srbija Group | — | — | — | — |
| 7675 | AGCO | 2026 | 2026 | — | — |
| 5733 | ATLAS Infrastructure / GIP ATLAS Holdings Ltd | — | — | — | — |
| 9017 | Bionics Institute | — | — | — | — |
| 4003 | Bolton Group | 2025 | 2021; 2025 | 2025 | 2025 |
| 4167 | TELUS | 2030 | — | 2030 | 2025; 2030 |
| 3432 | Tata Chemicals Limited | — | — | — | — |
| 9969 | Ferrero Group | 2030 | — | — | 2025 |
| 8370 | UPL | 2025 | — | 2025 | 2025 |
| 7846 | Siemens | 2020; 2025; 2030 | — | — | — |
| 8536 | TPG | 2022 | — | — | — |
| 6226 | SCG Chemicals Public Company Limited | 2030; 2050 | — | — | 2023; 2025 |
| 9101 | Nestlé | 2020; 2050 | 2020 | 2020 | 2020; 2025 |
| 3806 | Aluminium Bahrain (Alba) | 2060 | 2023 | — | — |
| 9599 | Julius Baer Group | — | 2020 | 2020 | — |
| 8830 | PPB Group Berhad | — | — | — | — |
| 5626 | Ruffer | 2050 | — | — | — |
| 9330 | Tele2 | — | — | — | — |
| 5966 | Barilla | — | — | — | — |
| 8564 | Williams-Sonoma, Inc. | 2025; 2030 | — | — | 2021 |
| 9660 | Stellantis N.V. (FCA and PSA predecessor reporting) | 2020 | — | 2020 | — |
| 6932 | Legal & General Group Plc | 2023; 2030 | — | — | — |
| 6863 | Intesa Sanpaolo | 2030; 2050 | 2030 | — | — |
| 3896 | Grape King Bio | 2035 | 2022; 2023; 2024; 2025; 2026; 2030; 2035 | — | 2023 |
| 3700 | Grape King Bio | — | — | — | 2024 |
| 9277 | Power Grid Corporation of India | — | 2022 | — | — |
| 2050 | Seiko Epson | 2025; 2030; 2050 | 2021; 2023 | — | 2050 |
| 4021 | Neapco | 2031 | — | — | — |
| 5781 | Howden Group Holdings | — | — | — | — |
| 7526 | FinDreams Battery | — | — | — | 2025 |
| 3318 | Li & Fung | 2030 | — | 2025; 2030 | 2025 |
| 7956 | Veolia Environnement | — | — | — | — |
| 7103 | GBL | — | — | — | — |
| 7109 | T. Rowe Price | 2040 | — | — | 2025 |
| 3487 | PotlatchDeltic | — | — | — | — |
| 6517 | Pan American Silver | 2021; 2050 | — | 2021 | 2021 |
| 3934 | Celestica | 2020; 2025 | — | — | 2020 |
| 4496 | Dow | 2025; 2030; 2050 | 2025 | 2024; 2025 | 2021; 2025; 2030; 2035 |
| 2929 | bioMérieux | 2020 | — | 2020 | 2020 |
| 7329 | Sri Trang Agro-Industry Public Company Limited | 2026 | — | 2026 | 2026 |
| 3003 | J.D. Irving, Limited | 2023 | — | — | 2030 |
| 7505 | U. S. Steel | 2030; 2050 | — | — | — |
| 3289 | Hilton | 2030 | — | 2030 | 2023; 2030 |
| 9114 | Arconic | — | — | — | — |
| 7014 | Lamb Weston / Meijer | 2020; 2030 | 2030 | 2030 | 2020; 2030 |
| 7919 | Cardinal Health | 2030 | 2022 | — | — |
| 6539 | Beach Energy | 2023; 2024; 2030; 2050 | — | — | — |
| 4645 | Tesco | 2020; 2025; 2030; 2035; 2050 | 2030 | — | 2020 |
| 653 | Mitsubishi Electric | 2024; 2030; 2031; 2050; 2051 | — | 2024 | 2024; 2035; 2036 |
| 5980 | Diageo | — | — | — | — |
| 5963 | Connexia | — | — | — | — |
| 4595 | NTT DATA | 2021; 2022; 2025; 2030; 2040; 2050 | 2022; 2030 | — | 2021; 2022; 2025; 2030 |
| 3290 | Acea | — | — | 2018 | 2016 |
| 6908 | LafargeHolcim | 2022; 2030 | — | 2022; 2030 | 2022; 2030 |
| 8756 | JPMorgan Chase | — | — | — | — |
| 7315 | Sartorius Group | 2021; 2030 | 2021 | — | — |
| 2667 | Prada | — | — | — | 2021 |
| 5819 | Hitachi Rail | 2030; 2050 | — | — | — |
| 8959 | Arch Capital | 2030 | — | — | — |
| 7696 | Domino’s | 2032; 2050 | — | — | — |
| 4986 | Diebold Nixdorf | — | 2022; 2023 | — | — |
| 8892 | Experian | 2024; 2025; 2030 | — | — | 2024 |
| 4991 | PVH | 2030 | 2030 | — | 2030 |
| 9792 | Renault Group | 2022; 2025; 2030; 2040; 2050 | — | — | 2030 |
| 8491 | Shenzhen Mindray Bio-medical Electronics Co., Ltd. | — | — | — | — |
| 8986 | Fermenta Biotech Limited | 2021 | — | — | — |
| 3170 | Summa Equity | — | — | — | — |
| 3876 | TJC | — | — | — | — |
| 6832 | Imperial Brands | 2030; 2040 | — | 2030 | 2030 |
| 5577 | Sabelt | — | — | — | — |
| 9019 | Sunnova | — | — | — | — |
| 5135 | MOMENI | 2023; 2025; 2035 | — | — | 2023 |
| 9515 | Altice France | 2030; 2040 | — | — | 2022; 2023; 2025 |
| 5605 | Seaway7 | 2023; 2035; 2050 | 2025; 2030 | — | 2025 |

## Remaining review flags

| Report | Decision | Topic/year | Reason |
| --- | --- | --- | --- |
| 5281 | Exclude | renewable_energy / 2035 | The 2035 year directly dates portfolio carbon neutrality. Renewable electricity appears as a measure and as part of an undated portfolio description; no separate renewable deadline is stated. Retain the deadline-inheritance boundary for review. |
| 3523 | Exclude | renewable_energy / 2023 | The 2023 deadline dates zero-carbon homes and embodied-carbon assessment/offsetting. Renewable electricity and solar are described as design elements, without a separately dated quantified renewable outcome. Flag deadline inheritance for review. |
| 7967 | Exclude | emissions / 2025 | The headline calls this a by-2025 target, but its explicit explanatory footnote separates year-end-2024 achievement from 2025 reporting. Recommend retaining only the outcome deadline, 2024, rather than turning the reporting year into an additional target. The competing explicit headline wording warrants final adjudication. |
| 6948 | Include | renewable_energy / 2023 | Messer is explicitly a partner in expanding the green-hydrogen project to six MW by 2023 and will market its output in the region. This concerns its marketed renewable-fuel product rather than a wholly unrelated organization. Retain a boundary flag because the plant is described as EnBW-owned and the text does not specify Messer equity or investment responsibility. |
| 8583 | Include | waste / 2026 | The company explicitly states an objective to build the Salamandre unit as early as 2026 in order to gasify nearly 70,000 tonnes of non-recyclable waste each year. This is a concrete quantified waste-recovery project with an expressed year, not merely a policy or undated annual rate. Keep the existing boundary flag because the outcome is energy recovery, rather than directly stated recycling or landfill diversion. |
| 5733 | Exclude | emissions / 2050 | Engagement seeks information or commitments toward a science-based pathway to 2050, without a quantified emissions endpoint or explicitly named net-zero end state for that deadline. |
| 4167 | Exclude | renewable_energy / 2025 | The introduction says 100% renewable energy by 2025, but both the formal goal table and detailed current climate goals say renewable OR low-emitting electricity. The detailed formulation permits nonrenewable low-emitting supply and gives no minimum renewable share. Recommend exclusion using the precise target wording, but the explicit contradictory introduction makes this a real source ambiguity. |
| 4167 | Exclude | waste / 2023 | The 50% copy-paper goal combines recycled and renewable materials, so it need not require a quantified recycled-content outcome. |
| 9969 | Exclude | emissions / 2025 | The 2025 deadline applies to cumulative plastic savings from the new box design. The adjacent 30% carbon-footprint improvement is a product characteristic, not a separately dated GHG outcome. |
| 7846 | Exclude | waste / 2020 | The StE program ends in 2020 but its dated description supplies no numerical waste reduction; the nearby zero-landfill ambition is not explicitly assigned that deadline. |
| 8536 | Include | emissions / 2022 | On re-reading alongside two independent reviewers, early 2022 most naturally schedules both verification and the coordinated offset true-up needed to neutralize 2021 operational emissions. Include this own-company carbon-neutral outcome milestone, while retaining a flag because a narrower grammatical reading dates verification alone.2021 remains the emissions vintage, not the deadline. |
| 8536 | Exclude | emissions / 2021 | The survey goal belongs only to an investee and is excluded by the fixed rule. The separate operational paragraph says anticipated 2021 emissions were already preemptively offset; 2021 is the inventory period, not an explicit outcome deadline. Keep the annual-neutrality timing ambiguity visible, consistent with the training Microsoft boundary. |
| 6226 | Exclude | water / 2022 | The water table labels 2022 performance as 11%; its 5% withdrawal-reduction target has no explicit deadline. Do not attach a performance-column year. |
| 6226 | Exclude | waste / 2022 | Zero landfill is an undated target alongside a 2022 performance column showing zero, not an explicit 2022 deadline. |
| 6226 | Exclude | waste / 2030 | The million-tonne green-polymer target mixes recycled/recyclable products with renewable-feedstock products, which do not necessarily ensure a quantified waste or recycled-content outcome. |
| 9101 | Include | renewable_energy / 2020 | The own-company objectives block explicitly starts By 2020 and names procurement of 100% of our electricity from renewable sources. That is a direct company outcome under a deadline header, not merely a third-party RE100 goal or program name. Retain a flag because with the shortest practical timescale could mean the 2020 commitment is to pursue the aim rather than finish procurement by then; the surrounding narrative does not settle this qualification. |
| 9101 | Exclude | emissions / 2030 | Zero environmental impact is a broad ambition, not an explicitly named GHG/net-zero target; the report dates zero net GHG at 2050. |
| 9101 | Exclude | waste / 2030 | The company's dated action is By 2020 to accelerate progress. The later explanatory paragraph expressly identifies the halving-by-2030 outcome as UN SDG 12.3: per-capita global food waste at retail and consumer levels. It does not explicitly commit Nestle's own operations, products or supply chain to halve a defined waste amount by 2030. Following the fixed other-organizations/global-goal boundary, exclude. Keep the adoption-versus-support flag because the sentence occurs under Our objectives and another reviewer interprets this as adoption. |
| 3806 | Exclude | emissions / 2035 | The 30% reduction by 2035 is explicitly the national strategy; Alba does not separately adopt that quantified date for its own emissions. |
| 8830 | Exclude | waste / 2022 | 93.8% hazardous-waste recovery appears in the FY 2022 waste-accounting passage, with no explicit target completion date. |
| 9330 | Exclude | emissions / 2020 | The action is to investigate the possibility of carbon neutrality by 2020, not a commitment to attain it; later text repeats that exploratory wording. |
| 9660 | Exclude | waste / 2020 | Zero waste is an undated WCM principle. Although 2020 is described as the end of the old long-term target set, the report does not explicitly attach it to that zero-waste outcome. |
| 3896 | Include | renewable_energy / 2022 | Tentatively retain the 1% renewable milestone in 2022, with a stronger layout caveat than the other intermediate years. The timeline lists seven ordered RE100 percentages and seven future year columns from 2022 through 2035; dated narrative says purchased green electricity will begin in May 2022. The 2023=2%, 2025=4%, 2030=15% and 2035=100% anchors corroborate the row. However, unlike 2024 and 2026, the raw text alone does not uniquely rule out attaching 1% to one of the earlier historical columns. The exact association remains unresolved without layout information. |
| 3896 | Include | renewable_energy / 2024 | Retain the 3% renewable milestone as a flagged recovered timeline association. The independent closed-period goals establish 2% by 2023 and 4% by 2025. In the ordered timeline, 3% is between those percentages and 2024 is the only intervening year. This is stronger than simply borrowing a strategy date, but the flattened source still omits explicit cell coordinates. |
| 3896 | Include | renewable_energy / 2026 | Retain the 5% renewable milestone as a flagged recovered timeline association. The 4% goal is independently dated to the end of 2024-2025, and the narrative independently fixes 15% to 2030. The timeline has 5% between those percentages and 2026 is the only intervening year. The separate 2026-and-beyond goal column alone would not establish a 2026 deadline, so the timeline is essential. |
| 3700 | Include | waste / 2024 | Tentatively retain the first-column product target: develop 1-2 sustainable products using plastic-free paper and recyclable materials. The source begins with three target-period headers, with 2023-2024 first, and the first Product Liability block contains this target before later packaging and process ambitions. This is a recoverable table interpretation, but the flattened columns interleave text and the exact cell association is not certain. Use the period end 2024 and preserve the layout flag; do not import targets from the separate Grape King report. |
| 3700 | Exclude | waste / 2027 | The later column is 2027 and beyond, not an explicit end year for its packaging-reduction work. |
| 2050 | Exclude | renewable_energy / 2050 | The RE100 initiative is described as targeting 2050, while Epson explicitly sets its own deadline at 2023; broader adoption versus background framework is uncertain. |
| 2050 | Exclude | water / 2020 | The achieved FY 2020 reduction is 2.5%, but the stated target is only previous-year usage or less; no specific numerical reduction or named end-state target is given. |
| 2050 | Exclude | waste / 2020 | The report says its reduction goal was not met, but does not quantify that goal; current performance and annual-rate limits do not supply a qualifying target. |
| 4021 | Exclude | emissions / 2025 | Annual years on a modelled reduction chart are axis labels without independently stated numerical milestone outcomes. |
| 5781 | Exclude | emissions / 2022 | The phrase continued our commitment to offsetting our global footprint in FY22 may look like a dated all-emissions goal, but this retrospective passage describes offsets already retired and FY22 is also the footprint vintage. No explicit original completion deadline is stated. Recommend exclusion under the achievement-date rule; parent should adjudicate the commitment wording. |
| 7109 | Exclude | emissions / 2030 | A 50% reduction by 2030 is described as best-practice guidance suggested to Avantor, not its accepted target. |
| 4496 | Include | waste / 2021 | Revise my earlier exclusion recommendation to a flagged inclusion. This is a scheduled own-company mattress-recycling production project, with a specific recycled-polyol product composition of up to 50%, commencing in the second half of 2021. The fixed prompt permits numerical product outcomes and does not require a minimum guaranteed recycled share. The remaining ambiguity is whether the product capability is being adopted as the dated project outcome, rather than only described as a product specification. |
| 7505 | Exclude | emissions / 2023 | Battery locomotive conversions are due by 2023, but the quantified 63-bus equivalence combines CO2, NOx and SOx rather than specifying a GHG reduction amount. Review classification under the fixed quantified-GHG rule. |
| 653 | Include | emissions / 2051 | The roadmap explicitly prints Fiscal 2051 for value-chain net zero, whereas prose repeatedly says 2050. Fiscal/calendar representation may explain this, but the unchanged rules do not authorize correcting an explicit year. |
| 653 | Include | waste / 2036 | The source explicitly states FY 2036 for100% effective use of waste plastics, in addition to calendar 2035 in prose. Preserve the printed fiscal-year deadline rather than silently converting it; keep the fiscal/calendar representation flag. |
| 4595 | Exclude | renewable_energy / 2040 | The supplied text explicitly dates carbon neutrality at offices and other facilities toFY 2040.100% renewable energy is described as a method for that outcome, without a separately explicit office-renewable deadline. The report separately dates data-center renewable power 2030. Retain the deadline-inheritance flag, consistent with the frozen training DigitalBridge decision. |
| 3290 | Include | waste / 2016 | Provisional inclusion under the same broad waste-recovery project interpretation used for ENGIE. The source explicitly connects waste-to-energy to reducing waste volume, dates completion of the San Vittore line revamp to end-2016, and describes roughly 360,000 tonnes of treatment when fully operational. Preserve the flag: the maximum throughput requires a new Environmental Impact Assessment, and the source does not separately date that approval or promise that maximum throughput in 2016. |
| 3290 | Exclude | renewable_energy / 2016 | The 50 MW projected waste-to-energy capacity includes both fossil and renewable fractions. The report gives historical renewable shares, not a quantified renewable capacity target for 2016. |
| 8892 | Include | waste / 2024 | Five identified single-use plastic categories are to be completely eliminated or replaced with renewable/reusable alternatives in FY24. Review whether the alternative wording guarantees the specified plastic-waste outcome. |
| 5135 | Include | waste / 2023 | Retaining80% of the existing Galerie Luise building fabric rather than demolishing it is a quantified material-preservation/waste-prevention outcome linked to the planned 2023 refurbishment. Include under waste reduction, but flag the boundary because the prompt does not expressly list building reuse and no waste tonnage is stated. |
