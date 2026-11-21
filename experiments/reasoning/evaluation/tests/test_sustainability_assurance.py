"""Offline regression tests for sustainability assurance scoring.

Run from the repository with:
    python -m unittest discover -s experiments/reasoning/evaluation/tests -v

The module is loaded by file path so DocETL package imports and its API clients are
not required. ASSURANCE_EVALUATOR_PATH and ASSURANCE_REFERENCE_DIR support a
staged implementation and the optional read-only real-reference self-check.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


def load_evaluator():
    here = Path(__file__).resolve().parent
    candidates = []
    if os.environ.get("ASSURANCE_EVALUATOR_PATH"):
        candidates.append(Path(os.environ["ASSURANCE_EVALUATOR_PATH"]))
    candidates.extend(
        [
            here.parent / "sustainability_assurance.py",
            here / "sustainability_assurance.py",
        ]
    )
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(
                "assurance_evaluator_under_test", path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise RuntimeError("Cannot locate sustainability_assurance.py")


EVAL = load_evaluator()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class AssuranceEvaluatorTests(unittest.TestCase):
    """Use a named positive, unnamed positive, negatives, and sensitive record."""

    def test_evidence_groups_accept_alternatives_without_duplicate_credit(self):
        quotes = [
            "appendix completed engagement",
            "PricewaterhouseCoopers Taiwan",
            "BSI greenhouse gas",
            "intro PwC verification",
        ]
        groups = [
            {"id": "pwc", "alternatives": [[0, 1], [3]]},
            {"id": "bsi", "alternatives": [[2]]},
        ]
        for indices in ([0, 1, 2], [3, 2], [0, 1, 2, 3]):
            predicted = [quotes[i] for i in indices]
            result = EVAL.evidence_overlap_counts(quotes, predicted, groups)
            self.assertEqual(
                {k: result[k] for k in ("tp", "fp", "fn")}, {"tp": 2, "fp": 0, "fn": 0}
            )
            self.assertTrue(
                EVAL._complete_reference_evidence(quotes, predicted, groups)
            )
        for piece in (0, 1):
            result = EVAL.evidence_overlap_counts(
                quotes, [quotes[piece], quotes[2]], groups
            )
            self.assertEqual(
                {k: result[k] for k in ("tp", "fp", "fn")}, {"tp": 1, "fp": 0, "fn": 1}
            )
            self.assertEqual(result["partial_group_ids"], ["pwc"])
            self.assertFalse(
                EVAL._complete_reference_evidence(
                    quotes, [quotes[piece], quotes[2]], groups
                )
            )
        self.assertFalse(
            EVAL._complete_reference_evidence(
                quotes, [quotes[3], quotes[2], "unreviewed extra"], groups
            )
        )

    def test_invalid_reference_groups_cannot_create_free_matches(self):
        bad_groups = [
            [],
            [{"id": "x", "alternatives": []}],
            [{"id": "x", "alternatives": [[]]}],
            [{"id": "x", "alternatives": [[True, 1]]}],
            [{"id": "x", "alternatives": [[0, 2]]}],
            [{"id": "x", "alternatives": [[0, 0, 1]]}],
            [{"id": "x", "alternatives": [[0]]}],
            [{"id": "x", "alternatives": [[0]]}, {"id": "x", "alternatives": [[1]]}],
        ]
        for groups in bad_groups:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                EVAL.evidence_overlap_counts(["one", "two"], ["one", "two"], groups)

    def test_evidence_groups_are_audited_and_preserve_legacy_counts_elsewhere(self):
        baseline = self.score(self.gold)
        grouped = [{"id": "ey", "provider_ids": ["EY"], "alternatives": [[0]]}]
        self.gold[0]["assurance_evidence_groups"] = grouped
        self.reset_reference()
        with self.assertRaisesRegex(ValueError, "evidence group mismatch"):
            self.score(self.gold)
        self.audit["records"][0]["assurance_evidence_groups"] = copy.deepcopy(grouped)
        self.reset_reference()
        result = self.score(self.gold)
        for field in ("provider_micro", "evidence_presence", "quote_grounding"):
            self.assertEqual(result[field], baseline[field])
        self.assertEqual(
            result["evidence_overlap"]["f1"], baseline["evidence_overlap"]["f1"]
        )
        self.assertEqual(
            result["evidence_overlap"]["explicitly_grouped_report_ids"], [1]
        )

    def test_teco_corrected_reference_accepts_both_bundles(self):
        reference_dir = os.environ.get("ASSURANCE_REFERENCE_DIR")
        data_dir = (
            Path(reference_dir) if reference_dir else EVAL.DEFAULT_GROUND_TRUTH.parent
        )
        path = data_dir / "sustainability_assurance_train_gt.json"
        if not path.exists():
            self.skipTest("Actual reference unavailable")
        truth = next(r for r in json.loads(path.read_text()) if r["id"] == 6177)
        if "assurance_evidence_groups" not in truth:
            self.skipTest("TECO reference revision not installed")
        quotes = truth["assurance_evidence"]
        groups = truth["assurance_evidence_groups"]
        for indices in ([0, 1, 2], [3, 2]):
            result = EVAL.evidence_overlap_counts(
                quotes, [quotes[i] for i in indices], groups
            )
            self.assertEqual(
                {k: result[k] for k in ("tp", "fp", "fn")}, {"tp": 2, "fp": 0, "fn": 0}
            )

    def test_evidence_overlap_threshold_and_normalization(self):
        self.assertEqual(EVAL.evidence_jaccard("a b", "a b c d"), 0.5)
        half = EVAL.evidence_overlap_counts(["a b"], ["a b c d"])
        self.assertEqual({k: half[k] for k in ("tp", "fp", "fn")}, {"tp": 1, "fp": 0, "fn": 0})
        below = EVAL.evidence_overlap_counts(["a b"], ["a b c d e"])
        self.assertEqual({k: below[k] for k in ("tp", "fp", "fn")}, {"tp": 0, "fp": 1, "fn": 1})
        groups = [{"id": "bundle", "alternatives": [[0, 1]]}]
        grouped = EVAL.evidence_overlap_counts(["a b", "e f"], ["a b c d", "e f g h"], groups)
        self.assertEqual({k: grouped[k] for k in ("tp", "fp", "fn")}, {"tp": 1, "fp": 0, "fn": 0})
        self.assertEqual(EVAL.evidence_overlap_counts(["a b"], ["a b c"])["tp"], 1)
        self.assertEqual(
            EVAL.evidence_jaccard(
                "GHG: independently\nverified; / PwC.", "pwc ghg independently verified"
            ),
            1,
        )
        self.assertEqual(EVAL.evidence_jaccard("...", ".,;:"), 0)

    def test_evidence_overlap_many_to_many_empty_and_duplicate_counts(self):
        matched = EVAL.evidence_overlap_counts(["a b", "a b c"], ["a b c", "a\nb c"])
        self.assertEqual(
            {k: matched[k] for k in ("tp", "fp", "fn")}, {"tp": 2, "fp": 0, "fn": 0}
        )
        self.assertEqual(len(matched["prediction_quotes"]), 1)
        self.assertEqual(EVAL.evidence_overlap_counts(["a b"], [])["fn"], 1)
        self.assertEqual(EVAL.evidence_overlap_counts([], ["a b"])["fp"], 1)
        self.assertEqual(EVAL.evidence_overlap_counts([], [])["tp"], 0)

    def test_evidence_overlap_does_not_approve_negation_or_splicing_semantically(self):
        self.assertGreater(
            EVAL.evidence_jaccard(
                "Our data was independently assured by EY",
                "Our data was not independently assured by EY",
            ),
            0.5,
        )
        predictions = copy.deepcopy(self.gold)
        predictions[0]["assurance_evidence"] = [
            self.ey_quote + " [...] " + self.alternative
        ]
        result = self.score(predictions)
        row = self.row(result, 1)
        self.assertEqual(row["evidence_overlap"]["tp"], 1)
        self.assertEqual(row["evidence_status"], "ungrounded")
        self.assertFalse(row["verified_assurance"])

    def test_evidence_overlap_aggregates_all_ids_and_is_perfect_on_reference(self):
        perfect = self.score(self.gold)
        self.assertEqual(perfect["evidence_overlap"]["f1"], 1)
        self.assertEqual(perfect["evidence_overlap"]["tp"], 3)
        self.assertEqual(perfect["evidence_overlap"]["comparison"], ">=")
        self.assertEqual(
            perfect["sensitivity_without_policy_sensitive"]["evidence_overlap"]["tp"], 2
        )
        missing = self.score([])
        self.assertEqual(missing["evidence_overlap"]["fn"], 3)
        self.assertEqual(missing["evidence_overlap"]["f1"], 0)

    def test_parenthetical_alias_requires_two_known_names_for_the_same_provider(self):
        aliases = EVAL._aliases(
            {
                "provider_normalization": {
                    "aliases": {
                        "BSI": ["British Standards Institution"],
                        "EY": ["Ernst & Young LLP"],
                    }
                }
            }
        )
        self.assertEqual(
            EVAL._providers(
                [
                    "BSI (British Standards Institution)",
                    "British Standards Institution (BSI)",
                    "BSI",
                ],
                aliases,
            ),
            {"BSI"},
        )
        for value in [
            "BSI (EY)",
            "BSI (Unknown Institute)",
            "Unknown Institute (BSI)",
            "British Standards (BSI)",
            "BSI and EY",
        ]:
            with self.subTest(value=value):
                actual = EVAL._providers([value], aliases)
                self.assertEqual(len(actual), 1)
                self.assertTrue(next(iter(actual)).startswith("unrecognized:"))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="assurance-evaluator-tests-")
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.source_path = self.directory / "source.json"
        self.gt_path = self.directory / "gold.json"
        self.audit_path = self.directory / "gold_audit.json"
        self.results_path = self.directory / "predictions.json"
        self.review_path = self.directory / "reviews.json"
        self.ey_quote = "EY independently assured our 2022 greenhouse gas inventory."
        self.alternative = "EY independently verified the same GHG data."
        self.unnamed_quote = (
            "The 2020 energy totals were independently verified by an external expert."
        )
        self.deloitte_quote = "Deloitte & Touche LLP completed a limited assurance review of our water data."
        self.financial_quote = "Deloitte & Touche LLP audited our financial statements."
        self.source = [
            {
                "id": 1,
                "tot_text_raw": "Report one.\n"
                + self.ey_quote
                + "\n"
                + self.alternative
                + "\n"
                + self.financial_quote
                + "\nEY\nSignature.",
            },
            {"id": 2, "tot_text_raw": "Report two. " + self.unnamed_quote},
            {
                "id": 3,
                "tot_text_raw": "No external assurance was obtained for this ESG report.",
            },
            {"id": 4, "tot_text_raw": "Report four. " + self.deloitte_quote},
            {
                "id": 5,
                "tot_text_raw": "There is no assurance that profits will increase.",
            },
        ]
        self.gold = [
            {
                "id": 1,
                "assurance_providers": ["EY"],
                "assurance_evidence": [self.ey_quote],
            },
            {
                "id": 2,
                "assurance_providers": [],
                "assurance_evidence": [self.unnamed_quote],
            },
            {"id": 3, "assurance_providers": [], "assurance_evidence": []},
            {
                "id": 4,
                "assurance_providers": ["Deloitte"],
                "assurance_evidence": [self.deloitte_quote],
            },
            {"id": 5, "assurance_providers": [], "assurance_evidence": []},
        ]
        self.write(self.source_path, self.source)
        source_by_id = {r["id"]: r["tot_text_raw"] for r in self.source}
        records = []
        for row in self.gold:
            text = source_by_id[row["id"]]
            spans = []
            for quote in row["assurance_evidence"]:
                start = text.index(quote)
                spans.append(
                    {
                        "start": start,
                        "end": start + len(quote),
                        "text": quote,
                        "provider_ids": row["assurance_providers"],
                        "kind": "assurance_assertion",
                    }
                )
            records.append(
                {
                    **copy.deepcopy(row),
                    "source_text_sha256": sha(text.encode()),
                    "assurance_supported": bool(row["assurance_evidence"]),
                    "eligible": None if row["id"] == 4 else row["id"] != 5,
                    "evidence_spans": spans,
                    "audit_spans": [],
                }
            )
        self.audit = {
            "source": {"sha256": sha(self.source_path.read_bytes())},
            "records": records,
            "provider_normalization": {
                "aliases": {
                    "EY": ["Ernst & Young LLP"],
                    "Deloitte": ["Deloitte & Touche LLP"],
                }
            },
            "summary": {"policy_sensitive_provider_records": [4]},
            "reference_status": "synthetic regression fixture",
            "split": "train",
        }
        self.reset_reference()

    @staticmethod
    def write(path, value):
        Path(path).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def reset_reference(self):
        self.write(self.gt_path, self.gold)
        self.write(self.audit_path, self.audit)

    def score(self, predictions, reviews=None):
        self.write(self.results_path, predictions)
        if reviews is not None:
            self.write(self.review_path, reviews)
        return EVAL.evaluate_results(
            "unit-test",
            self.results_path,
            self.gt_path,
            self.source_path,
            audit_file=self.audit_path,
            evidence_reviews_file=self.review_path if reviews is not None else None,
        )

    @staticmethod
    def row(result, rid):
        return next(row for row in result["per_report"] if row["id"] == rid)

    def alternative_predictions(self):
        predictions = copy.deepcopy(self.gold)
        predictions[0]["assurance_evidence"] = [self.alternative]
        return predictions

    def reviewed(self, result, *, supports=True, names=None, relevant=True):
        reviews = copy.deepcopy(result["evidence_review_template"])
        for row in reviews["records"]:
            row.update(
                supports_assurance=supports,
                supported_providers=["EY"] if names is None else names,
                all_quotes_relevant=relevant,
                reviewer="offline regression reviewer",
                rationale="Checked the contiguous source quote and the asserted ESG engagement.",
            )
        return reviews

    def test_perfect_reference_and_explicit_all_empty_outputs(self):
        perfect = self.score(self.gold)
        self.assertEqual(perfect["provider_micro_f1"], 1)
        self.assertEqual(perfect["quote_grounding"]["precision"], 1)
        self.assertEqual(
            perfect["semantic_evidence"]["metrics"]["joint_output_accuracy"], 1
        )
        self.assertEqual(perfect["coverage"]["unresolved_filter_eligibility_ids"], [4])
        empty = self.score(
            [
                {"id": r["id"], "assurance_providers": [], "assurance_evidence": []}
                for r in self.gold
            ]
        )
        self.assertEqual(
            empty["provider_micro"],
            {"tp": 0, "fp": 0, "fn": 2, "precision": None, "recall": 0, "f1": 0},
        )
        self.assertEqual(empty["evidence_presence"]["fn"], 3)
        self.assertIsNone(empty["quote_grounding"]["precision"])
        self.assertEqual(
            empty["semantic_evidence"]["metrics"]["joint_output_accuracy"], 2 / 5
        )

    def test_omission_penalizes_both_named_and_unnamed_positives(self):
        result = self.score([self.gold[2], self.gold[4]])
        self.assertEqual(result["coverage"]["missing_positive_report_ids"], [1, 2, 4])
        self.assertEqual(result["provider_micro"]["fn"], 2)
        self.assertEqual(result["evidence_presence"]["fn"], 3)
        self.assertEqual(result["coverage"]["eligible_positive_retention"], 0)
        self.assertEqual(self.row(result, 2)["evidence_status"], "empty")
        self.assertFalse(self.row(result, 2)["joint_output_correct"])
        wholly_missing = self.score([])
        self.assertEqual(wholly_missing["coverage"]["output_reports"], 0)
        self.assertEqual(wholly_missing["provider_micro_f1"], 0)

    def test_aliases_deduplicate_and_unknown_names_remain_false_positives(self):
        predictions = copy.deepcopy(self.gold)
        predictions[0]["assurance_providers"] = [
            "ＥＹ",
            "Ernst & Young LLP",
            "Imaginary Assurance Ltd",
        ]
        predictions[3]["assurance_providers"] = ["Deloitte & Touche LLP"]
        result = self.score(predictions)
        self.assertEqual(result["provider_micro"]["tp"], 2)
        self.assertEqual(result["provider_micro"]["fp"], 1)
        self.assertEqual(result["provider_micro_f1"], 0.8)
        self.assertEqual(self.row(result, 1)["duplicate_provider_entries"], 1)
        self.assertIn(
            "unrecognized:imaginary assurance ltd",
            self.row(result, 1)["predicted_providers"],
        )
        self.assertFalse(self.row(result, 1)["joint_output_correct"])

    def test_invalid_ids_types_and_normalized_duplicate_ids_fail(self):
        invalid = [True, 1.0, "1.0", "", None, {}, "-1", 999]
        for bad_id in invalid:
            with self.subTest(id=bad_id), self.assertRaises(ValueError):
                self.score(
                    [
                        {
                            "id": bad_id,
                            "assurance_providers": [],
                            "assurance_evidence": [],
                        }
                    ]
                )
        for bad_rows in [
            {},
            [None],
            [{"assurance_providers": [], "assurance_evidence": []}],
            [self.gold[0], {**self.gold[0], "id": "001"}],
        ]:
            with self.subTest(rows=bad_rows), self.assertRaises(ValueError):
                self.score(bad_rows)
        accepted = copy.deepcopy(self.gold)
        accepted[0]["id"] = "001"
        self.assertEqual(self.score(accepted)["provider_micro_f1"], 1)

    def test_malformed_output_lists_are_not_silently_coerced(self):
        for key in EVAL.OUTPUT_FIELDS:
            for value in [None, "EY", [1], [None], [""], ["  "], {}]:
                with (
                    self.subTest(field=key, value=value),
                    self.assertRaises(ValueError),
                ):
                    self.score([{**self.gold[0], key: value}])
            missing = copy.deepcopy(self.gold[0])
            del missing[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.score([missing])

    def test_whitespace_only_changes_and_duplicate_quotes_are_allowed(self):
        predictions = copy.deepcopy(self.gold)
        whitespace_quote = self.ey_quote.replace(" ", "\n\t ")
        predictions[0]["assurance_evidence"] = [whitespace_quote, self.ey_quote]
        result = self.score(predictions)
        row = self.row(result, 1)
        self.assertEqual(row["duplicate_evidence_entries"], 1)
        self.assertEqual(row["evidence_status"], "reference_verified")
        self.assertEqual(result["quote_grounding"]["quote_count"], 3)
        self.assertEqual(
            result["semantic_evidence"]["metrics"]["joint_output_accuracy"], 1
        )

    def test_spliced_paraphrased_case_or_punctuation_changes_are_ungrounded(self):
        bad_quotes = [
            "EY independently assured our inventory.",
            "EY checked the 2022 greenhouse gas emissions.",
            self.ey_quote.lower(),
            self.ey_quote.replace(".", "!"),
        ]
        for quote in bad_quotes:
            with self.subTest(quote=quote):
                predictions = copy.deepcopy(self.gold)
                predictions[0]["assurance_evidence"] = [quote]
                result = self.score(predictions)
                self.assertEqual(self.row(result, 1)["evidence_status"], "ungrounded")
                self.assertEqual(result["provider_micro_f1"], 1)
                self.assertEqual(
                    result["quote_grounding"]["ungrounded_report_ids"], [1]
                )
                self.assertLess(
                    result["semantic_evidence"]["metrics"]["supported_provider_micro"][
                        "f1"
                    ],
                    1,
                )

    def test_signature_or_financial_quote_is_grounded_but_not_auto_supported(self):
        for quote in ["EY", self.financial_quote]:
            with self.subTest(quote=quote):
                predictions = copy.deepcopy(self.gold)
                predictions[0]["assurance_evidence"] = [quote]
                result = self.score(predictions)
                self.assertTrue(self.row(result, 1)["quotes"][0]["grounded"])
                self.assertEqual(self.row(result, 1)["evidence_status"], "needs_review")
                self.assertIsNone(result["semantic_evidence"]["metrics"])
                rejected = self.score(
                    predictions,
                    self.reviewed(result, supports=False, names=[], relevant=False),
                )
                self.assertEqual(rejected["provider_micro_f1"], 1)
                self.assertEqual(
                    self.row(rejected, 1)["supported_provider_counts"],
                    {"tp": 0, "fp": 1, "fn": 1},
                )
                self.assertFalse(self.row(rejected, 1)["joint_output_correct"])

        # Negative evidence is not part of the two-field output contract, even when
        # a reviewer correctly concludes that the quote does not establish assurance.
        predictions = copy.deepcopy(self.gold)
        predictions[2]["assurance_evidence"] = [self.source[2]["tot_text_raw"]]
        result = self.score(predictions)
        reviewed_negative = self.score(
            predictions, self.reviewed(result, supports=False, names=[], relevant=True)
        )
        self.assertFalse(self.row(reviewed_negative, 3)["joint_output_correct"])
        self.assertEqual(reviewed_negative["evidence_presence"]["fp"], 1)
        self.assertEqual(
            reviewed_negative["semantic_evidence"]["metrics"]["joint_output_accuracy"],
            4 / 5,
        )

    def test_alternative_quote_is_pending_until_saved_review_is_completed(self):
        predictions = self.alternative_predictions()
        pending = self.score(predictions)
        self.assertEqual(pending["semantic_evidence"]["pending_report_ids"], [1])
        self.assertIsNone(pending["semantic_evidence"]["metrics"])
        unfilled = self.score(predictions, pending["evidence_review_template"])
        self.assertEqual(unfilled["semantic_evidence"]["pending_report_ids"], [1])
        approved = self.score(predictions, self.reviewed(pending))
        self.assertEqual(self.row(approved, 1)["evidence_status"], "reviewed")
        self.assertEqual(
            approved["semantic_evidence"]["metrics"]["joint_output_accuracy"], 1
        )

    def test_saved_review_is_bound_to_prediction_and_reference(self):
        predictions = self.alternative_predictions()
        approved = self.reviewed(self.score(predictions))
        for change in ["evidence", "provider", "reference"]:
            with self.subTest(change=change):
                new_predictions = copy.deepcopy(predictions)
                reviews = copy.deepcopy(approved)
                if change == "evidence":
                    new_predictions[0]["assurance_evidence"] = [self.ey_quote]
                elif change == "provider":
                    new_predictions[0]["assurance_providers"] = ["Deloitte"]
                else:
                    reviews["reference_sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    self.score(new_predictions, reviews)
        # Equivalent whitespace and aliases intentionally preserve the fingerprint.
        equivalent = copy.deepcopy(predictions)
        equivalent[0]["assurance_providers"] = ["Ernst & Young LLP"]
        equivalent[0]["assurance_evidence"] = [self.alternative.replace(" ", "\n")]
        self.assertEqual(self.score(equivalent, approved)["provider_micro_f1"], 1)
        altered_source = copy.deepcopy(self.source)
        altered_source[0]["tot_text_raw"] += " New source text."
        self.write(self.source_path, altered_source)
        with self.assertRaisesRegex(ValueError, "Source file hash"):
            self.score(predictions, approved)
        # Even an internally consistent newly annotated source invalidates old reviews.
        new_audit = copy.deepcopy(self.audit)
        new_audit["source"]["sha256"] = sha(self.source_path.read_bytes())
        new_audit["records"][0]["source_text_sha256"] = sha(
            altered_source[0]["tot_text_raw"].encode()
        )
        self.write(self.audit_path, new_audit)
        with self.assertRaisesRegex(ValueError, "different reference/source bundle"):
            self.score(predictions, approved)

    def test_invalid_reviews_cannot_invent_support_or_override_bad_quotes(self):
        predictions = self.alternative_predictions()
        approved = self.reviewed(self.score(predictions))
        bad_updates = [
            {"supported_providers": ["Deloitte"]},
            {"supports_assurance": False},
            {"supports_assurance": "true"},
            {"all_quotes_relevant": None},
            {"reviewer": ""},
            {"rationale": ""},
        ]
        for update in bad_updates:
            with self.subTest(update=update), self.assertRaises(ValueError):
                reviews = copy.deepcopy(approved)
                reviews["records"][0].update(update)
                self.score(predictions, reviews)
        # Even a review with a matching fingerprint cannot approve ungrounded output.
        for evidence in [[], ["An invented, unsupported quote."]]:
            with (
                self.subTest(evidence=evidence),
                self.assertRaisesRegex(ValueError, "cannot override"),
            ):
                changed = copy.deepcopy(predictions)
                changed[0]["assurance_evidence"] = evidence
                reviews = copy.deepcopy(approved)
                reviews["records"][0]["prediction_sha256"] = EVAL._fingerprint(
                    "1", {"EY"}, evidence
                )
                self.score(changed, reviews)

    def test_sensitive_records_do_not_change_main_denominator(self):
        predictions = copy.deepcopy(self.gold)
        predictions[3]["assurance_providers"] = ["Imaginary Assurance Ltd"]
        result = self.score(predictions)
        self.assertEqual(result["provider_micro_f1"], 0.5)
        sensitivity = result["sensitivity_without_policy_sensitive"]
        self.assertEqual(sensitivity["excluded_ids"], [4])
        self.assertEqual(sensitivity["report_count"], 4)
        self.assertEqual(sensitivity["provider_micro"]["f1"], 1)
        self.assertEqual(result["report_count"], 5)

    def test_reference_corruption_is_rejected(self):
        for mode in ["gold", "span", "text_hash", "alias_collision", "source_ids"]:
            with self.subTest(mode=mode):
                self.reset_reference()
                audit = copy.deepcopy(self.audit)
                gold = copy.deepcopy(self.gold)
                if mode == "gold":
                    gold[0]["assurance_providers"] = []
                    self.write(self.gt_path, gold)
                elif mode == "span":
                    audit["records"][0]["evidence_spans"][0]["start"] += 1
                elif mode == "text_hash":
                    audit["records"][0]["source_text_sha256"] = "0" * 64
                elif mode == "alias_collision":
                    audit["provider_normalization"]["aliases"]["Deloitte"].append("EY")
                else:
                    audit["records"].pop()
                self.write(self.audit_path, audit)
                with self.assertRaises(ValueError):
                    self.score(self.gold)

    def test_cli_refuses_to_overwrite_inputs_or_collide_outputs(self):
        self.write(self.results_path, self.gold)
        original = self.results_path.read_bytes()
        common = [
            str(self.results_path),
            "--ground-truth",
            str(self.gt_path),
            "--source",
            str(self.source_path),
            "--audit",
            str(self.audit_path),
        ]
        for args in [
            ["--output", str(self.results_path)],
            [
                "--output",
                str(self.directory / "same.json"),
                "--review-template",
                str(self.directory / "same.json"),
            ],
        ]:
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                EVAL.main(common + args)
        self.assertEqual(self.results_path.read_bytes(), original)

    def test_actual_train_reference_self_scores_with_default_arguments(self):
        reference_dir = os.environ.get("ASSURANCE_REFERENCE_DIR")
        data_dir = (
            Path(reference_dir) if reference_dir else EVAL.DEFAULT_GROUND_TRUTH.parent
        )
        gold = data_dir / "sustainability_assurance_train_gt.json"
        source = data_dir / "train" / "sustainability.json"
        audit = data_dir / "sustainability_assurance_train_gt_audit.json"
        if not all(path.is_file() for path in [gold, source, audit]):
            self.skipTest(
                "Actual annotated training reference unavailable; synthetic regression cases still run"
            )
        before = {path: sha(path.read_bytes()) for path in [gold, source, audit]}
        with mock.patch.multiple(
            EVAL, DEFAULT_GROUND_TRUTH=gold, DEFAULT_SOURCE=source
        ):
            result = EVAL.evaluate_results("reference-self-check", gold)
        self.assertEqual(result["report_count"], 40)
        self.assertEqual(result["provider_micro_f1"], 1)
        self.assertEqual(result["provider_micro"]["tp"], 21)
        self.assertEqual(result["evidence_presence"]["tp"], 24)
        self.assertEqual(result["quote_grounding"]["precision"], 1)
        self.assertTrue(result["semantic_evidence"]["review_complete"])
        self.assertEqual(
            result["semantic_evidence"]["metrics"]["joint_output_accuracy"], 1
        )
        self.assertEqual(
            before, {path: sha(path.read_bytes()) for path in [gold, source, audit]}
        )


if __name__ == "__main__":
    unittest.main()
