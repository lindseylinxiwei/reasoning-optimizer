"""Sustainability assurance for views/runner.py: 100 test reports, one query.

Documents   experiments/reasoning/data/test/sustainability_assurance.json (100 reports, no filter: see
            sustainability_common.py)
Query       "assurance": the map extract_esg_assurance of experiments/reasoning/pipelines/sustainability_assurance.yaml
            (its LLM filter is not run), returning assurance_providers and assurance_evidence
Answers     the reference providers after the evaluator's alias normalisation (sustainability_assurance.py
            _aliases / _providers); per report tp / fp / fn of canonical providers; an unknown name stays a false
            positive. quality = provider micro F1 from summed counts (the evaluator's primary scalar; evidence
            quotes are not graded, as there).
Evidence    one target per provider evidence group, else per provider, else one for unnamed assurance
            (test100_assurance.py load_records)
"""
from runner import Query
import sustainability_common as sc

NAME = "assurance"
OUT = sc.SD / "out" / "views" / "assurance"
QUALITY = "provider_f1"

SOURCE = sc.R / "data/test/sustainability_assurance.json"
GT = sc.R / "data/sustainability_assurance_test_gt.json"
AUDIT = sc.R / "data/sustainability_assurance_test_gt_audit.json"
PIPELINE = sc.R / "pipelines/sustainability_assurance.yaml"

EV = sc.module(sc.R / "evaluation/sustainability_assurance.py", "views_assurance_evaluator")
_gt_list, _gt_bytes = EV._load(GT)
_src_list, _src_bytes = EV._load(SOURCE)
_audit, _ = EV._load(AUDIT)
_GOLD, _SOURCE = EV._index(_gt_list, "ground truth"), EV._index(_src_list, "source")
EV._validate_reference(_GOLD, _SOURCE, _audit, _src_bytes)                  # hashes, offsets, IDs
ALIASES = EV._aliases(_audit)
_RECORDS = {str(r["id"]): r for r in _audit["records"]}

TEMPLATE = sc.map_prompt(PIPELINE, "extract_esg_assurance")
SCHEMA = {"type": "object",
          "properties": {"assurance_providers": {"type": "array", "items": {"type": "string"}},
                         "assurance_evidence": {"type": "array", "items": {"type": "string"}}},
          "required": ["assurance_providers", "assurance_evidence"], "additionalProperties": False}
# new_workloads/stage1_jev.py TARGETS["assurance"]
JEV_TARGET = ("external_assurance",
              "Passages stating that an external organization independently assured, verified or audited "
              "the sustainability or ESG information in this report, including assurance statements and "
              "the name of the assurance provider.")
_ROWS = sc.source_rows(SOURCE)


def docs(n):
    return sc.make_docs(_ROWS, OUT, n)


def queries(spec):
    return [Query("assurance", "external assurance providers", "External organizations that assured the report's ESG data",
                  lambda doc: JEV_TARGET, lambda text, doc: sc.fill(TEMPLATE, text), SCHEMA, "sustainability")]


def gold(doc, query):
    """answers: the canonical reference providers; targets: test100_assurance.load_records."""
    text = _SOURCE[doc.key]["tot_text_raw"]
    r = _RECORDS[doc.key]
    spans = sc.spans(text, r["evidence_spans"])
    targets = []
    if r.get("assurance_evidence_groups"):
        targets = [[[spans[i] for i in alt] for alt in g["alternatives"]] for g in r["assurance_evidence_groups"]]
    elif r["assurance_providers"]:
        for p in r["assurance_providers"]:
            own = [s for s, e in zip(spans, r["evidence_spans"]) if p in e["provider_ids"]]
            targets.append([own or spans])
    elif spans:
        targets.append([spans])
    return EV._providers(_GOLD[doc.key]["assurance_providers"], ALIASES), targets


def score(query, answers, parsed):
    actual = EV._providers(sc.strings((parsed or {}).get("assurance_providers")), ALIASES)
    return {"tp": len(actual & answers), "fp": len(actual - answers), "fn": len(answers - actual), "docs": 1,
            "empty_view": int(parsed is None)}


def quality(c):
    tp, fp, fn = (c.get(k, 0) for k in ("tp", "fp", "fn"))
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0      # the evaluator's _prf: zero support is 0
