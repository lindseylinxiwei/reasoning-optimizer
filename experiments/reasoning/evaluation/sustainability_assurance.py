"""Offline evaluation of the sustainability assurance workload.

Provider micro-F1 is the optimization metric. Quote grounding and semantic evidence
support are separate: a verbatim financial-audit quote is not ESG assurance.
Semantic support of alternative quotes requires a saved review. Reference-overlap
F1 is computed separately using word-set Jaccard >= 0.5 against selected GT quotes.
See experiments/reasoning/workloads/sustainability_assurance/README.md for usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata


EVALUATOR_VERSION = "sustainability-assurance-v1.4"
EVIDENCE_JACCARD_THRESHOLD = 0.5
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_GROUND_TRUTH = DATA_DIR / "sustainability_assurance_train_gt.json"
DEFAULT_SOURCE = DATA_DIR / "train/sustainability.json"
DEFAULT_AUDIT = DATA_DIR / "sustainability_assurance_train_gt_audit.json"
OUTPUT_FIELDS = ("assurance_providers", "assurance_evidence")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _load(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), raw


def _id(value):
    if type(value) is int:
        return str(value)
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return str(int(value))
    raise ValueError(f"Expected an integer report id, got {value!r}")


def _index(rows, label):
    if not isinstance(rows, list):
        raise ValueError(f"{label} must be a JSON array of report objects")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"Every {label} row must be an object with id")
        rid = _id(row["id"])
        if rid in indexed:
            raise ValueError(
                f"Duplicate report id {rid} in {label}; gather chunks before scoring"
            )
        indexed[rid] = row
    return indexed


def _strings(value, label):
    if not isinstance(value, list) or any(
        not isinstance(s, str) or not s.strip() for s in value
    ):
        raise ValueError(f"{label} must be a list of nonempty strings (or [])")
    return value


def _whitespace(text):
    # Evidence allows whitespace changes ONLY: no case/punctuation/fuzzy matching.
    return " ".join(text.split())


def evidence_jaccard(left, right):
    """CUAD-style word-set overlap, with robust whitespace and no empty tokens.

    Like CUAD: remove . , ; :, lowercase, replace / with spaces. Unlike its
    literal split(' '), split() handles OCR newlines and does not count empty
    tokens. No stemming, synonyms, dehyphenation, or semantic inference.
    """

    def words(value):
        for punctuation in ".,;:":
            value = value.replace(punctuation, "")
        return set(value.lower().replace("/", " ").split())

    a, b = words(left), words(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def _reference_groups(gold_quotes, groups=None):
    """Validate OR alternatives of AND quote-index bundles; never allow free TPs."""
    if groups is None:
        return [
            {"id": f"quote_{i}", "alternatives": [[i]]} for i in range(len(gold_quotes))
        ]
    if not isinstance(groups, list) or bool(groups) != bool(gold_quotes):
        raise ValueError("Evidence groups must cover the nonempty reference quotes")
    if len({_whitespace(q) for q in gold_quotes}) != len(gold_quotes):
        raise ValueError(
            "Grouped reference quotes must be unique after whitespace normalization"
        )
    identifiers, covered = set(), set()
    for group in groups:
        if (
            not isinstance(group, dict)
            or not isinstance(group.get("id"), str)
            or not group["id"].strip()
        ):
            raise ValueError("Evidence group needs a nonempty string id")
        if group["id"] in identifiers:
            raise ValueError("Duplicate evidence group id")
        identifiers.add(group["id"])
        alternatives = group.get("alternatives")
        if not isinstance(alternatives, list) or not alternatives:
            raise ValueError("Evidence group needs nonempty alternatives")
        for indices in alternatives:
            if not isinstance(indices, list) or not indices:
                raise ValueError("Evidence alternative needs nonempty quote indices")
            if any(
                type(i) is not int or not 0 <= i < len(gold_quotes) for i in indices
            ):
                raise ValueError("Invalid evidence quote index")
            if len(indices) != len(set(indices)):
                raise ValueError("Duplicate quote index in evidence alternative")
            covered.update(indices)
    if covered != set(range(len(gold_quotes))):
        raise ValueError("Evidence groups must cover every reference quote")
    return groups


def _complete_reference_evidence(gold_quotes, predicted_quotes, groups=None):
    """Exact known evidence only; Jaccard overlap never establishes semantics."""
    gold = [_whitespace(q) for q in gold_quotes]
    predicted = {_whitespace(q) for q in predicted_quotes}
    if groups is None:
        return predicted == set(gold)
    groups = _reference_groups(gold, groups)
    return predicted <= set(gold) and all(
        any(
            all(gold[i] in predicted for i in alternative)
            for alternative in group["alternatives"]
        )
        for group in groups
    )


def evidence_overlap_counts(gold_quotes, predicted_quotes, groups=None):
    """CUAD-style many-to-many counts; the matching threshold is inclusive >= .5.

    Explicit groups count once when any complete alternative bundle matches.
    Without groups, each distinct gold quote is a singleton target as in v1.2.
    FP counts predictions matching no reference quote. Matching fragments of
    incomplete bundles are not FPs, but earn no group TP and are diagnosed.
    """
    gold = list(dict.fromkeys(_whitespace(q) for q in gold_quotes))
    reference_groups = _reference_groups(
        gold_quotes if groups is not None else gold, groups
    )
    predicted = list(dict.fromkeys(_whitespace(q) for q in predicted_quotes))
    matrix = [[evidence_jaccard(g, p) for p in predicted] for g in gold]
    matched_gold = [
        any(value >= EVIDENCE_JACCARD_THRESHOLD for value in row) for row in matrix
    ]
    matched_predicted = [
        any(row[i] >= EVIDENCE_JACCARD_THRESHOLD for row in matrix)
        for i in range(len(predicted))
    ]
    matched_groups = [
        any(
            all(matched_gold[i] for i in alternative)
            for alternative in group["alternatives"]
        )
        for group in reference_groups
    ]
    return {
        "tp": sum(matched_groups),
        "fp": sum(not flag for flag in matched_predicted),
        "fn": sum(not flag for flag in matched_groups),
        "reference_unit_count": len(reference_groups),
        "reference_mode": "annotated_alternative_groups"
        if groups is not None
        else "singleton_excerpts",
        "reference_groups": reference_groups,
        "unmatched_group_ids": [
            g["id"]
            for g, matched in zip(reference_groups, matched_groups)
            if not matched
        ],
        "partial_group_ids": [
            g["id"]
            for g, matched in zip(reference_groups, matched_groups)
            if not matched
            and any(matched_gold[i] for alt in g["alternatives"] for i in alt)
        ],
        "reference_quotes": gold,
        "prediction_quotes": predicted,
        "jaccard_matrix_gold_by_prediction": matrix,
        "unmatched_gold_indices": [
            i for i, flag in enumerate(matched_gold) if not flag
        ],
        "unmatched_prediction_indices": [
            i for i, flag in enumerate(matched_predicted) if not flag
        ],
    }


def _name(name):
    # Exact matching after typographic normalization, not fuzzy entity matching.
    name = unicodedata.normalize("NFKD", name).casefold().replace("\u00ad", "")
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = name.replace("&", " and ")
    return " ".join(re.sub(r"[^\w]+|_", " ", name).split())


def _aliases(audit):
    aliases = {}
    for canonical, variants in audit["provider_normalization"]["aliases"].items():
        for variant in [canonical, *_strings(variants, f"aliases for {canonical}")]:
            key = _name(variant)
            if not key or (key in aliases and aliases[key] != canonical):
                raise ValueError(f"Empty or ambiguous provider alias: {variant!r}")
            aliases[key] = canonical
    return aliases


def _providers(values, aliases):
    # Preserve unknown names as false-positive candidates, never silently discard them.
    result = set()
    for value in values:
        canonical = aliases.get(_name(value))
        if canonical is None:
            # Accept name (acronym) only when BOTH independently resolve to the
            # same known entity. Never accept a known name with an unknown or
            # conflicting parenthetical by simply discarding the qualifier.
            match = re.fullmatch(
                r"\s*([^()]+?)\s*\(([^()]+)\)\s*", unicodedata.normalize("NFKC", value)
            )
            if match:
                left, right = (aliases.get(_name(part)) for part in match.groups())
                if left is not None and left == right:
                    canonical = left
        result.add(canonical or f"unrecognized:{_name(value)}")
    return result


def _prf(tp, fp, fn):
    # Undefined precision/recall are null; zero-support F1 is 0 (never free credit).
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def _binary(pairs):
    pairs = list(pairs)
    tp = sum(expected and actual for expected, actual in pairs)
    fp = sum(not expected and actual for expected, actual in pairs)
    fn = sum(expected and not actual for expected, actual in pairs)
    tn = sum(not expected and not actual for expected, actual in pairs)
    return {
        **_prf(tp, fp, fn),
        "tn": tn,
        "accuracy": (tp + tn) / len(pairs) if pairs else None,
    }


def _fingerprint(rid, providers, evidence):
    value = [rid, sorted(providers), sorted(set(evidence))]
    return _sha(json.dumps(value, ensure_ascii=False).encode())


def _validate_reference(gold, source, audit, source_bytes):
    audit_rows = _index(audit["records"], "audit")
    if not gold or set(gold) != set(source) or set(gold) != set(audit_rows):
        raise ValueError(
            "Source, ground truth and audit must cover the same nonempty set of IDs"
        )
    if _sha(source_bytes) != audit["source"]["sha256"]:
        raise ValueError("Source file hash differs from the annotated input")
    for rid, truth in gold.items():
        row = audit_rows[rid]
        text = source[rid].get("tot_text_raw")
        if (
            not isinstance(text, str)
            or _sha(text.encode()) != row["source_text_sha256"]
        ):
            raise ValueError(f"Source text hash mismatch for {rid}")
        for key in OUTPUT_FIELDS:
            _strings(truth.get(key), f"ground truth {rid}.{key}")
            if truth[key] != row[key]:
                raise ValueError(f"Ground truth/audit mismatch for {rid}.{key}")
        if truth["assurance_providers"] and not truth["assurance_evidence"]:
            raise ValueError(f"Ground truth {rid} has providers without evidence")
        if row["assurance_supported"] is not bool(truth["assurance_evidence"]):
            raise ValueError(f"Ground truth presence mismatch for {rid}")
        if row["eligible"] is not None and type(row["eligible"]) is not bool:
            raise ValueError(f"Invalid filter eligibility for {rid}")
        spans = row["evidence_spans"]
        groups = truth.get("assurance_evidence_groups")
        if groups != row.get("assurance_evidence_groups"):
            raise ValueError(f"Ground truth/audit evidence group mismatch for {rid}")
        if groups is not None:
            _reference_groups(truth["assurance_evidence"], groups)
            for group in groups:
                providers = _strings(
                    group.get("provider_ids"), f"evidence group {rid} provider_ids"
                )
                if not set(providers) <= set(truth["assurance_providers"]):
                    raise ValueError(f"Unknown evidence group provider for {rid}")
        if [s["text"] for s in spans] != truth["assurance_evidence"]:
            raise ValueError(f"Reference evidence/span mismatch for {rid}")
        for span in spans + row.get("audit_spans", []):
            start, end = span["start"], span["end"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end <= len(text)
                or text[start:end] != span["text"]
            ):
                raise ValueError(f"Invalid reference source span for {rid}")
    return audit_rows


def _load_reviews(path, reference_hash, predictions, aliases):
    if path is None:
        return {}
    reviews, _ = _load(path)
    if reviews.get("reference_sha256") != reference_hash:
        raise ValueError(
            "Evidence reviews refer to a different reference/source bundle"
        )
    indexed = _index(reviews.get("records"), "evidence reviews")
    if set(indexed) - set(predictions):
        raise ValueError("Evidence review includes an ID absent from predictions")
    completed = {}
    for rid, row in indexed.items():
        pred = predictions[rid]
        names = _providers(pred["assurance_providers"], aliases)
        evidence = [_whitespace(q) for q in pred["assurance_evidence"]]
        if row.get("prediction_sha256") != _fingerprint(rid, names, evidence):
            raise ValueError(f"Stale evidence review for report {rid}")
        keys = ("supports_assurance", "supported_providers", "all_quotes_relevant")
        if all(row.get(k) is None for k in keys):
            continue  # An unfilled template is explicitly pending, never approval.
        if type(row.get(keys[0])) is not bool or type(row.get(keys[2])) is not bool:
            raise ValueError(f"Review {rid} needs boolean support/relevance decisions")
        supported = _providers(
            _strings(row.get(keys[1]), f"review {rid} providers"), aliases
        )
        if not supported <= names or (supported and not row[keys[0]]):
            raise ValueError(
                f"Review {rid} supports providers absent from output or without assurance"
            )
        if not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
            raise ValueError(f"Review {rid} needs a reviewer")
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            raise ValueError(f"Review {rid} needs a rationale")
        completed[rid] = {**row, "supported_providers": sorted(supported)}
    return completed


def _summarize(rows):
    provider = _prf(
        *(sum(r["provider_counts"][key] for r in rows) for key in ("tp", "fp", "fn"))
    )
    quote_count = sum(len(r["quotes"]) for r in rows)
    grounded_count = sum(q["grounded"] for r in rows for q in r["quotes"])
    pending = [r["id"] for r in rows if r["evidence_status"] == "needs_review"]
    semantic = None
    if not pending:
        supported = _prf(
            *(
                sum(r["supported_provider_counts"][key] for r in rows)
                for key in ("tp", "fp", "fn")
            )
        )
        semantic = {
            "assurance_detection": _binary(
                (r["expected_assurance"], r["verified_assurance"]) for r in rows
            ),
            "supported_provider_micro": supported,
            "joint_output_accuracy": sum(r["joint_output_correct"] for r in rows)
            / len(rows)
            if rows
            else None,
        }
    eligible = [r for r in rows if r["filter_eligible"] is not None]
    positives = [
        r for r in rows if r["expected_assurance"] and r["filter_eligible"] is True
    ]
    return {
        "report_count": len(rows),
        "provider_micro": provider,
        "evidence_overlap": {
            **_prf(
                *(
                    sum(r["evidence_overlap"][key] for r in rows)
                    for key in ("tp", "fp", "fn")
                )
            ),
            "threshold": EVIDENCE_JACCARD_THRESHOLD,
            "comparison": ">=",
            "matching": "Jaccard >= 0.5; annotated groups use OR alternatives of AND quote bundles; other reports retain CUAD-style singleton excerpt targets. FP counts predictions matching no reference excerpt; partial bundles earn no TP.",
            "normalization": "Remove . , ; :; lowercase; replace / with a space; split on any whitespace; use word sets without empty tokens",
            "reference_quote_count": sum(
                len(r["evidence_overlap"]["reference_quotes"]) for r in rows
            ),
            "prediction_quote_count": quote_count,
            "reference_unit_count": sum(
                r["evidence_overlap"]["reference_unit_count"] for r in rows
            ),
            "explicitly_grouped_report_ids": [
                r["id"]
                for r in rows
                if r["evidence_overlap"]["reference_mode"]
                == "annotated_alternative_groups"
            ],
            "interpretation": "Overlap with selected reference excerpts, not semantic correctness, source grounding, or hallucination rate",
        },
        "provider_exact_set_accuracy": sum(r["providers_exact"] for r in rows)
        / len(rows)
        if rows
        else None,
        "evidence_presence": _binary(
            (r["expected_assurance"], bool(r["quotes"])) for r in rows
        ),
        "quote_grounding": {
            "quote_count": quote_count,
            "grounded_quote_count": grounded_count,
            "precision": grounded_count / quote_count if quote_count else None,
            "ungrounded_report_ids": [
                r["id"] for r in rows if any(not q["grounded"] for q in r["quotes"])
            ],
            "quoted_characters": sum(len(q["text"]) for r in rows for q in r["quotes"]),
        },
        "semantic_evidence": {
            "pending_report_ids": pending,
            "review_complete": not pending,
            "metrics": semantic,
        },
        "coverage": {
            "output_reports": sum(not r["missing_output"] for r in rows),
            "missing_report_ids": [r["id"] for r in rows if r["missing_output"]],
            "missing_positive_report_ids": [
                r["id"] for r in rows if r["missing_output"] and r["expected_assurance"]
            ],
            "eligible_positive_retention": sum(
                not r["missing_output"] for r in positives
            )
            / len(positives)
            if positives
            else None,
            "output_retention_vs_filter_eligibility": _binary(
                (r["filter_eligible"], not r["missing_output"]) for r in eligible
            ),
            "unresolved_filter_eligibility_ids": [
                r["id"] for r in rows if r["filter_eligible"] is None
            ],
        },
    }


def evaluate_results(
    method_name,
    results_file,
    ground_truth_file=None,
    original_json_file=None,
    *,
    audit_file=None,
    evidence_reviews_file=None,
):
    """Score all reference IDs, treating omitted output rows as empty predictions.

    Uses only local JSON files; no model/network calls. Wrong splits, duplicate IDs,
    malformed outputs, changed source text and stale reviews fail explicitly.
    ``provider_micro_f1`` is the primary scalar; it does not grade evidence semantics.
    """
    gt_path = (
        Path(ground_truth_file)
        if ground_truth_file is not None
        else DEFAULT_GROUND_TRUTH
    )
    source_path = (
        Path(original_json_file) if original_json_file is not None else DEFAULT_SOURCE
    )
    audit_path = (
        Path(audit_file)
        if audit_file is not None
        else gt_path.with_name(gt_path.stem + "_audit.json")
    )
    truth_list, truth_bytes = _load(gt_path)
    source_list, source_bytes = _load(source_path)
    audit, audit_bytes = _load(audit_path)
    prediction_list, prediction_bytes = _load(results_file)
    gold = _index(truth_list, "ground truth")
    source = _index(source_list, "source")
    predictions = _index(prediction_list, "predictions")
    audit_rows = _validate_reference(gold, source, audit, source_bytes)
    if set(predictions) - set(gold):
        raise ValueError(
            f"Output IDs outside the annotated split: {sorted(set(predictions) - set(gold))}"
        )
    for rid, pred in predictions.items():
        for key in OUTPUT_FIELDS:
            _strings(pred.get(key), f"prediction {rid}.{key}")
    aliases = _aliases(audit)
    for rid, truth in gold.items():
        if any(_name(p) not in aliases for p in truth["assurance_providers"]):
            raise ValueError(
                f"Ground truth provider missing from alias table for {rid}"
            )
    reference_hash = _sha(truth_bytes + b"\0" + audit_bytes + b"\0" + source_bytes)
    reviews = _load_reviews(evidence_reviews_file, reference_hash, predictions, aliases)
    rows, pending_reviews = [], []
    for rid, truth in gold.items():
        pred = predictions.get(rid, {key: [] for key in OUTPUT_FIELDS})
        expected = _providers(truth["assurance_providers"], aliases)
        actual = _providers(pred["assurance_providers"], aliases)
        normalized_text = _whitespace(source[rid]["tot_text_raw"])
        # Deduplicate quotes after whitespace normalization; order is irrelevant.
        evidence = list(
            dict.fromkeys(_whitespace(q) for q in pred["assurance_evidence"])
        )
        quotes = [{"text": q, "grounded": q in normalized_text} for q in evidence]
        grounded = all(q["grounded"] for q in quotes)
        reference_evidence = {_whitespace(q) for q in truth["assurance_evidence"]}
        judgment = None
        if not evidence:
            status = "empty"
            judgment = {
                "supports_assurance": False,
                "supported_providers": [],
                "all_quotes_relevant": True,
            }
        elif not grounded:
            status = "ungrounded"
            judgment = {
                "supports_assurance": False,
                "supported_providers": [],
                "all_quotes_relevant": False,
            }
        elif rid in reviews:
            status = "reviewed"
            judgment = reviews[rid]
        elif _complete_reference_evidence(
            truth["assurance_evidence"],
            evidence,
            truth.get("assurance_evidence_groups"),
        ):
            status = "reference_verified"
            judgment = {
                "supports_assurance": True,
                "supported_providers": sorted(actual & expected),
                "all_quotes_relevant": True,
            }
        else:
            status = "needs_review"
            pending_reviews.append(
                {
                    "id": truth["id"],
                    "prediction_sha256": _fingerprint(rid, actual, evidence),
                    "assurance_providers": pred["assurance_providers"],
                    "assurance_evidence": evidence,
                    "reference_providers": truth["assurance_providers"],
                    "reference_evidence": truth["assurance_evidence"],
                    "source_text_sha256": audit_rows[rid]["source_text_sha256"],
                    "supports_assurance": None,
                    "supported_providers": None,
                    "all_quotes_relevant": None,
                    "reviewer": "",
                    "rationale": "",
                }
            )
        if rid in reviews and status != "reviewed":
            raise ValueError(
                f"Review {rid} cannot override empty or ungrounded evidence"
            )
        tp = len(actual & expected)
        counts = {"tp": tp, "fp": len(actual - expected), "fn": len(expected - actual)}
        supported_counts = None
        verified, joint = None, None
        if judgment is not None:
            verified = judgment["supports_assurance"]
            supported = set(judgment["supported_providers"])
            supported_tp = len(actual & expected & supported)
            # Unsupported predictions remain FPs; do not drop them to improve precision.
            supported_counts = {
                "tp": supported_tp,
                "fp": len(actual) - supported_tp,
                "fn": len(expected) - supported_tp,
            }
            joint = (
                actual == expected
                and verified == bool(reference_evidence)
                and grounded
                and bool(evidence) == bool(reference_evidence)
                and judgment["all_quotes_relevant"]
                and actual <= supported
            )
        rows.append(
            {
                "id": truth["id"],
                "missing_output": rid not in predictions,
                "expected_providers": sorted(expected),
                "predicted_providers": sorted(actual),
                "provider_counts": counts,
                "providers_exact": actual == expected,
                "expected_assurance": bool(reference_evidence),
                "evidence_overlap": evidence_overlap_counts(
                    truth["assurance_evidence"],
                    evidence,
                    truth.get("assurance_evidence_groups"),
                ),
                "quotes": quotes,
                "duplicate_provider_entries": len(pred["assurance_providers"])
                - len(actual),
                "duplicate_evidence_entries": len(pred["assurance_evidence"])
                - len(evidence),
                "evidence_status": status,
                "evidence_judgment": judgment,
                "verified_assurance": verified,
                "supported_provider_counts": supported_counts,
                "joint_output_correct": joint,
                "filter_eligible": audit_rows[rid]["eligible"],
            }
        )
    metrics = _summarize(rows)
    sensitive = {
        _id(i) for i in audit["summary"].get("policy_sensitive_provider_records", [])
    }
    if sensitive - set(gold):
        raise ValueError("Policy-sensitive IDs are outside the reference split")
    return {
        "evaluator_version": EVALUATOR_VERSION,
        "method": method_name,
        "primary_metric": "provider_micro_f1",
        "provider_micro_f1": metrics["provider_micro"]["f1"],
        **metrics,
        "sensitivity_without_policy_sensitive": {
            "excluded_ids": [r["id"] for r in rows if _id(r["id"]) in sensitive],
            **_summarize([r for r in rows if _id(r["id"]) not in sensitive]),
        },
        "provenance": {
            "reference_status": audit["reference_status"],
            "reference_version": audit.get("reference_version", "train-v1"),
            "split": audit["split"],
            "reference_sha256": reference_hash,
            "results_sha256": _sha(prediction_bytes),
            "ground_truth_file": str(gt_path.resolve()),
            "audit_file": str(audit_path.resolve()),
            "source_file": str(source_path.resolve()),
            "source_sha256": _sha(source_bytes),
        },
        "metric_notes": [
            "Provider micro-F1 is the optimization metric; empty-empty sets add no true positives.",
            "Evidence presence measures nonempty output evidence, not semantic correctness.",
            "Grounding checks source substrings after whitespace normalization only; it does not establish assurance.",
            "Evidence overlap uses word-set Jaccard >= 0.5. Explicitly annotated evidence groups accept any complete alternative bundle once; remaining reports retain singleton excerpt targets. Additional valid passages may still be missing; negation or splicing may still match.",
            "Semantic metrics are null until all alternative grounded evidence is reviewed; pending is not wrong.",
            "Reference-matched evidence inherits the agent-reviewed reference quality, not independent human validation.",
            "Missing outputs are empty predictions; final output retention cannot distinguish filter loss from execution failure.",
            "Filter retention diagnostics exclude unresolved eligibility labels; extraction metrics include every reference ID.",
        ],
        "per_report": rows,
        "evidence_review_template": {
            "reference_sha256": reference_hash,
            "records": pending_reviews,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_file", help="Final per-report DocETL output JSON")
    parser.add_argument("--method-name", default="docetl")
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--evidence-reviews", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Write full metrics JSON; otherwise print to stdout"
    )
    parser.add_argument(
        "--review-template",
        type=Path,
        help="Write pending evidence judgments for offline review",
    )
    args = parser.parse_args(argv)
    # Prevent accidental replacement of inputs or of metrics by the review template.
    inputs = [
        Path(args.results_file),
        args.ground_truth,
        args.source,
        args.audit
        or args.ground_truth.with_name(args.ground_truth.stem + "_audit.json"),
    ]
    if args.evidence_reviews:
        inputs.append(args.evidence_reviews)
    outputs = [
        p.resolve() for p in (args.output, args.review_template) if p is not None
    ]
    if len(set(outputs)) != len(outputs) or set(outputs) & {
        p.resolve() for p in inputs
    }:
        parser.error(
            "Output paths must be distinct from each other and all input files"
        )
    try:
        result = evaluate_results(
            args.method_name,
            args.results_file,
            args.ground_truth,
            args.source,
            audit_file=args.audit,
            evidence_reviews_file=args.evidence_reviews,
        )
        rendered = (
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
        if args.review_template:
            args.review_template.parent.mkdir(parents=True, exist_ok=True)
            args.review_template.write_text(
                json.dumps(
                    result["evidence_review_template"], ensure_ascii=False, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
