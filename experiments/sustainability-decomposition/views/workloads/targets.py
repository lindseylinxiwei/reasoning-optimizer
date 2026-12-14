"""Sustainability environmental target deadlines for views/runner.py: 100 test reports, one query.

Documents   experiments/reasoning/data/test/sustainability_environmental_target_deadlines.json (100 reports)
Query       "targets": the map extract_environmental_target_deadlines of
            experiments/reasoning/pipelines/sustainability_environmental_target_deadlines.yaml, returning
            {topic, target_year} pairs. The pipeline's unnest and LLM reduce only regroup the pairs by topic across
            reports, so they are not run; each report is scored on its own map answer.
Answers     the reference (report, topic, year) memberships; per report tp / fp / fn of exact memberships, as in
            the evaluator's set scoring (sustainability_environmental_target_deadlines.py score_sets). quality =
            membership micro F1 from summed counts. An unknown topic or a year that is not a four-digit integer is a
            false positive, never an error.
Evidence    one target per reference (topic, year), its audit evidence spans as one group (test100_targets.py)
Jev         one combined description of the four topics. The old test100 run scored each chunk once per topic and
            kept the maximum, so its chunkjev_t0.5 cut is not the same as this one.
"""
from runner import Query
import sustainability_common as sc

NAME = "targets"
OUT = sc.SD / "out" / "views" / "targets"
QUALITY = "membership_f1"

SOURCE = sc.R / "data/test/sustainability_environmental_target_deadlines.json"
GT = sc.R / "data/sustainability_environmental_target_deadlines_test_gt.json"
AUDIT = sc.R / "data/sustainability_environmental_target_deadlines_test_gt_audit.json"
PIPELINE = sc.R / "pipelines/sustainability_environmental_target_deadlines.yaml"

EV = sc.module(sc.R / "evaluation/sustainability_environmental_target_deadlines.py", "views_targets_evaluator")
_GT, _SOURCE, _AUDIT_DOCS, _ = EV.load_reference(GT, SOURCE, AUDIT)       # validates hashes and offsets
EXPECTED = {}
for _t in EV.reference_triples(_GT):
    EXPECTED.setdefault(_t[0], set()).add(_t)

TEMPLATE = sc.map_prompt(PIPELINE, "extract_environmental_target_deadlines")
SCHEMA = {"type": "object",
          "properties": {"targets": {"type": "array", "items": {
              "type": "object", "properties": {"topic": {"type": "string"}, "target_year": {"type": "integer"}},
              "required": ["topic", "target_year"], "additionalProperties": False}}},
          "required": ["targets"], "additionalProperties": False}
JEV_TARGET = ("environmental_targets",
              "Passages stating the company's environmental targets together with a deadline year: greenhouse gas "
              "reduction, net zero or carbon neutrality; renewable energy or electricity; water use, reuse or "
              "replenishment; waste reduction, diversion, recycling, recycled content or zero waste.")
_ROWS = sc.source_rows(SOURCE)


def docs(n):
    return sc.make_docs(_ROWS, OUT, n)


def queries(spec):
    return [Query("targets", "environmental target deadlines", "Environmental targets and their deadline years, by topic",
                  lambda doc: JEV_TARGET, lambda text, doc: sc.fill(TEMPLATE, text), SCHEMA, "sustainability")]


def gold(doc, query):
    """answers: (report key, its reference triples); targets: one per reference (topic, year)."""
    text = _SOURCE[doc.key]["tot_text_raw"]
    return ((doc.key, EXPECTED.get(doc.key, set())),
            [[sc.spans(text, t["evidence"])] for t in _AUDIT_DOCS[doc.key]["targets"]])


def predicted(key, parsed):
    """Distinct (report, topic, year) triples of one map answer; malformed items stay as false positives."""
    out = set()
    for t in (parsed or {}).get("targets") or []:
        if isinstance(t, dict):
            out.add((key, t.get("topic") if isinstance(t.get("topic"), str) else repr(t.get("topic")),
                     t.get("target_year") if type(t.get("target_year")) is int else repr(t.get("target_year"))))
    return out


def score(query, answers, parsed):
    key, g = answers
    p = predicted(key, parsed)
    return {"tp": len(p & g), "fp": len(p - g), "fn": len(g - p), "docs": 1, "empty_view": int(parsed is None)}


def quality(c):
    return sc.f1(c.get("tp", 0), c.get("fp", 0), c.get("fn", 0))
