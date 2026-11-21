# Assurance: train40 reference and evaluation

The assurance query has its own evaluator and workload key, `sustainability_assurance`.
The original `sustainability` evaluator scores a different query. Evaluation reads local
JSON only; it does not execute a pipeline or call a model.

From the repository root, after a pipeline has produced its final per-report output:

```bash
python3 experiments/reasoning/evaluation/sustainability_assurance.py \
  experiments/reasoning/outputs/sustainability_assurance_baseline.json \
  --output experiments/reasoning/outputs/sustainability_assurance_metrics.json \
  --review-template experiments/reasoning/outputs/sustainability_assurance_reviews.json
```

Each output row must have `id`, `assurance_providers: list[str]`, and
`assurance_evidence: list[str]`; extra DocETL fields are allowed. Defaults use the
40-report training input, `sustainability_assurance_train_gt.json`, and its `_audit.json`
companion, resolved relative to the evaluator rather than the working directory.
`--ground-truth`, `--source`, and `--audit` can specify a matching reference bundle.

| Metric | Meaning |
| --- | --- |
| `provider_micro_f1` | Primary optimization metric: provider–report set F1 across all reference IDs. Empty–empty sets add no true positives. |
| `provider_micro` | TP/FP/FN and micro precision/recall/F1; aliases come from the audit file. |
| `evidence_presence` | Detection based on a nonempty evidence list, including unnamed-provider positives. This is a structural measure, not proof of valid evidence. |
| `evidence_overlap` | Word-set Jaccard **>= 0.5** against selected GT quotes, with CUAD-style many-to-many TP/FP/FN pooled across all reports. Reports reference-overlap precision/recall/F1, separately from semantic correctness. |
| `quote_grounding` | Fraction of distinct quotes that are continuous source substrings after whitespace normalization. Also reports ungrounded IDs and quoted character count. |
| `semantic_evidence` | Reviewed assurance detection, evidence-supported provider F1, and joint output accuracy. Metrics remain `null` while any alternative grounded evidence is awaiting review. |
| `coverage` | Missing outputs and positives, eligible-positive retention, and output retention versus known filter eligibility. |
| `sensitivity_without_policy_sensitive` | The same metrics after excluding HEINEKEN 5466 and Microsoft 6615, always reported alongside the full result. |

All 40 source IDs stay in the denominator. Missing rows become empty predictions,
so dropping a positive cannot improve recall. Final output alone cannot distinguish
filter loss from an execution failure. Eligibility diagnostics exclude 9948 and 4922,
whose filter labels are unresolved; their assurance extraction labels remain scored.
An omitted negative can be a correct empty extraction; output retention is reported
separately. Undefined precision/recall are `null`; zero-support F1 is zero.

Provider matching uses the audit's fixed alias table after case, accent, punctuation,
soft-hyphen, whitespace, and `&`/`and` normalization. Evaluator v1.1 additionally accepts
`name (acronym)` or `acronym (name)` only when both parts independently match known
aliases of the same provider (for example, `BSI (British Standards Institution)`).
Unknown or conflicting parenthetical qualifiers remain unmatched. It does not use fuzzy matching,
substring matching, or automatic corporate-suffix removal. Unknown provider names are
false-positive candidates marked `unrecognized:`. Duplicate aliases and duplicate
quotes are deduplicated for scores and counted in per-report diagnostics.

## Evidence review

Evaluator v1.2 adds automatic reference-overlap scoring. For each report it compares
each predicted quote against each GT quote: a GT quote matched by any prediction is
one TP, an unmatched GT quote is one FN, and a prediction matching no GT quote is one
FP. This follows CUAD's many-to-many counting, with the user's requested strict
`> 0.5` threshold (the repository's CUAD implementation uses `>= 0.5`). Counts are
pooled across all 40 reports. Missing outputs produce FNs for their GT quotes;
empty-empty reports add no TPs. Exact quotes after whitespace normalization are
deduplicated within each report.

Jaccard compares word sets after removing `. , ; :`, lowercasing, replacing `/`
with a space, and splitting on whitespace. Unlike CUAD's literal space split, empty
tokens are excluded and OCR newlines are treated as whitespace. There is no stemming,
synonym matching, or dehyphenation. Punctuation-only text cannot match. Each report
includes its full gold-by-prediction similarity matrix and unmatched quote indices.

This metric does not require exact source grounding. A spliced quote or a sentence
with an added negation may pass the overlap threshold. Conversely, a valid alternative
quote may not overlap a selected reference. The 40 current reference excerpts include
five provider signatures and one context passage; these are supporting fragments,
not 40 independent assurance claims. Consequently, `evidence_overlap.f1` is a proxy
for reference excerpt recovery, not an assurance accuracy or hallucination rate.
Provider F1 remains the optimization scalar, and the existing grounding and semantic
review diagnostics remain separate.

GT revision `train-v2-teco-alternatives` and evaluator v1.3 make a focused correction
for TECO (6177). Source review confirmed an additional valid PwC sentence at
characters 3731:3994. The GT retains the original appendix assertion and signature,
adds the introductory sentence, and records annotation-only
`assurance_evidence_groups` in both GT and audit. Within an alternative, all indexed
quotes are required (AND); alternatives within a group are interchangeable (OR):

- PwC: `[appendix assertion, signature]` OR `[introductory assertion]`.
- BSI: `[2017 GHG verification assertion]`.

TECO contributes two evidence-overlap targets, whichever valid alternative is used.
Providing both alternatives does not earn extra TPs. An incomplete assertion/signature
bundle leaves its group as an FN and appears in `partial_group_ids`; its matching
fragment is not an FP. FP still means a predicted quote matching no reference excerpt.
Only TECO is grouped in this revision; the other 39 records retain singleton excerpt
targets. There are now 41 stored reference excerpts and 39 overlap targets, so use the
recorded reference/evaluator versions when comparing scores. This is a targeted
correction, not a claim of exhaustive evidence alternatives for the whole dataset.

The model output schema remains unchanged. Exact known quotes covering a complete
alternative for every annotated group can pass the reference-verified semantic path;
Jaccard matches alone still cannot. The source file and all provider labels are
unchanged. The original GT/audit are archived under
`data/reference_versions/sustainability_assurance_train_v1/`; prior baseline scores
are preserved. Reference fingerprints change, so old saved reviews cannot silently
apply to the revised GT.

A quote can occur in the report while describing a financial audit, a future plan,
or explicit non-assurance. Grounding therefore does not establish semantic support.
The reference quotes are examples, not an exhaustive set of acceptable answers.

The evaluator recognizes the complete reference evidence set (ignoring order,
duplicates, and whitespace) as already reviewed. Empty and ungrounded evidence are
resolved deterministically. Other grounded evidence is `needs_review`, **not wrong**.
This includes shortened valid quotes, different valid passages, provider signatures
alone, and full-report quotations. Reviewers should read the surrounding source text
and apply the audit rubric, including independence, completed work, historical data,
and exclusions. An exact reference match inherits the agent-reviewed v1 labels;
it is not independent human validation.

The generated review file contains only pending reports. For each reviewed report fill:

- `supports_assurance`: whether the quotes jointly establish completed qualifying assurance.
- `supported_providers`: which **returned** providers the quotes actually support; `[]` is valid for unnamed assurance.
- `all_quotes_relevant`: whether every quote contributes focused support rather than unrelated material or a whole-report dump.
- `reviewer` and `rationale`: who reviewed it and why.

Leave the ID, hashes and quoted material unchanged. Unfilled entries remain pending.
Then re-score with `--evidence-reviews` pointing to the completed file (use a different
path for a new `--review-template` if desired). Reviews are bound to the source/reference
bundle and normalized predicted output; stale judgments fail validation. A review
cannot override a quote that is absent from the source. Unsupported predicted providers
remain false positives in the evidence-supported metric; they are not silently dropped.
Joint output accuracy requires the correct provider set, correct assurance presence,
grounded and relevant evidence, and support for every predicted provider. No blended
score hides missing semantic review.

The Python API follows the existing evaluator signature:

```python
from experiments.reasoning.evaluation.utils import get_evaluate_func

evaluate = get_evaluate_func("sustainability_assurance", mode="train")
metrics = evaluate("candidate", "output.json")
score = metrics["provider_micro_f1"]
```

The scorer registry, batch evaluation, MCTS metric selection, and Pareto metric
selection recognize this key. The callback rejects non-training splits because they
have no assurance labels. Existing experiment-launcher dataset defaults/CLI choices
are not extended here; use the direct evaluator or callback. Duplicate/unknown IDs,
malformed output schemas, inconsistent reference files, and changed source hashes
raise errors instead of silently producing scores.

Run the offline regression suite with:

```bash
python3 -m unittest discover -s experiments/reasoning/evaluation/tests -p 'test_sustainability_assurance.py' -v
```
