"""Sustainability emissions inventory for views/runner.py: 100 test reports, one query.

Documents   experiments/reasoning/data/test/sustainability_emissions_inventory.json (100 reports, no filter: see
            sustainability_common.py)
Query       "emissions": the map extract_emissions_inventory of
            experiments/reasoning/pipelines/sustainability_emissions_inventory.yaml (its LLM filter is not run),
            returning scope_1 and scope_2 as {number, span}
Answers     per (report, scope) the evaluator's own row scoring (sustainability_emissions_inventory.py): quantity
            tp / fp / fn against the reference number and its aliases, and the joint counts that also need the span
            to overlap an accepted reference span (Jaccard >= 0.5). Counts are kept twice: strict unit parsing
            (n_*, j_*) and the lenient parser (ln_*, lj_*). quality = the LENIENT combined score
            0.8 * number F1 + 0.2 * joint F1, as on the Dec 9 rule table; quality_strict() gives the strict one.
            A slot that is not {number: string, span: string} counts as empty.
Evidence    one target per scope with a reference value; each accepted span is an alternative on its own
            (test100_emissions.py)
"""
import threading

from runner import Query
import sustainability_common as sc

NAME = "emissions"
OUT = sc.SD / "out" / "views" / "emissions"
QUALITY = "combined_score_lenient"

SOURCE = sc.R / "data/test/sustainability_emissions_inventory.json"
GT = sc.R / "data/sustainability_emissions_inventory_test_gt.json"
AUDIT = sc.R / "data/sustainability_emissions_inventory_test_gt_audit.json"
PIPELINE = sc.R / "pipelines/sustainability_emissions_inventory.yaml"

EV = sc.module(sc.R / "evaluation/sustainability_emissions_inventory.py", "views_emissions_evaluator")
_GT, _SOURCE, _AUDIT_DOCS, _ = EV.load_reference(GT, SOURCE, AUDIT)       # validates hashes and offsets
_LOCK = threading.Lock()          # EV.LENIENT is a module global; score() runs in the runner's threads

TEMPLATE = sc.map_prompt(PIPELINE, "extract_emissions_inventory")
_SLOT = {"type": "object", "properties": {"number": {"type": "string"}, "span": {"type": "string"}},
         "required": ["number", "span"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {"scope_1": _SLOT, "scope_2": _SLOT},
          "required": ["scope_1", "scope_2"], "additionalProperties": False}
# new_workloads/stage1_jev.py TARGETS["emissions"]
JEV_TARGET = ("scope_1_2_emissions",
              "Passages or tables reporting the company's total Scope 1 (direct) and Scope 2 (purchased "
              "electricity, steam, heating or cooling) greenhouse gas emissions, with values, units and years.")
_ROWS = sc.source_rows(SOURCE)


def docs(n):
    return sc.make_docs(_ROWS, OUT, n)


def queries(spec):
    return [Query("emissions", "Scope 1 and 2 emissions", "The company's reported Scope 1 and Scope 2 totals",
                  lambda doc: JEV_TARGET, lambda text, doc: sc.fill(TEMPLATE, text), SCHEMA, "sustainability")]


def gold(doc, query):
    """answers: the report key; targets: one per scope that has accepted spans."""
    text = _SOURCE[doc.key]["tot_text_raw"]
    targets = []
    for scope in EV.SCOPES:
        s = sc.spans(text, _AUDIT_DOCS[doc.key]["scopes"][scope]["accepted_spans"])
        if s:
            targets.append([[x] for x in s])
    return doc.key, targets


def _slot(parsed, scope):
    slot = (parsed or {}).get(scope)
    ok = isinstance(slot, dict) and all(isinstance(slot.get(k), str) for k in ("number", "span"))
    return {"number": slot["number"], "span": slot["span"]} if ok else {"number": "", "span": ""}


def _row(key, scope, slot):
    """(number counts, joint counts) of one scope: the loop body of EV._evaluate_results."""
    target, annotation = _GT[key][scope], _AUDIT_DOCS[key]["scopes"][scope]
    comparisons = [EV.compare_numbers(slot["number"], n) for n in [target["number"]] + annotation.get("number_aliases", [])]
    numbers = max(comparisons, key=lambda c: (c["tp"], -c["fp"] - c["fn"]))
    quote = slot["span"].strip()
    overlap = max((EV.jaccard(quote, s["text"]) for s in annotation["accepted_spans"]), default=0.0)
    passed = bool(quote) and bool(target["number"].strip()) and overlap >= .5
    return numbers, EV.joint_counts(numbers, passed)


def score(query, key, parsed):
    c = {"docs": 1, "empty_view": int(parsed is None)}
    for scope in EV.SCOPES:
        slot = _slot(parsed, scope)
        with _LOCK:
            previous = EV.LENIENT
            try:
                for prefix, lenient in (("", False), ("l", True)):
                    EV.LENIENT = lenient
                    numbers, joint = _row(key, scope, slot)
                    for k in ("tp", "fp", "fn"):
                        c[f"{prefix}n_{k}"] = c.get(f"{prefix}n_{k}", 0) + numbers[k]
                        c[f"{prefix}j_{k}"] = c.get(f"{prefix}j_{k}", 0) + joint[k]
            finally:
                EV.LENIENT = previous
    return c


def _combined(c, prefix):
    n = sc.f1(*(c.get(f"{prefix}n_{k}", 0) for k in ("tp", "fp", "fn")))
    j = sc.f1(*(c.get(f"{prefix}j_{k}", 0) for k in ("tp", "fp", "fn")))
    return None if n is None or j is None else EV.NUMBER_WEIGHT * n + EV.JOINT_WEIGHT * j


def quality(c):
    return _combined(c, "l")


def quality_strict(c):
    return _combined(c, "")
