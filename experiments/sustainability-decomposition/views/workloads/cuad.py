"""CUAD for views/runner.py: the 100 held-out contracts, one query per clause type (41).

Documents   experiments/reasoning/data/test/cuad.json (disjoint from the 40 train contracts)
Queries     the 41 clause definitions of pipelines/cuad.yaml, each asked on its own
Answers     CUAD-master_clauses.csv, scored with the official span match (evaluation/cuad.py); quality = F1
Evidence    the CSV answers located in the contract text (data/gold_offsets_csv.json in OUT, built by
            build_cuad_offsets.py), one target per answer; any occurrence of the answer string counts
"""
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

SD = Path(__file__).resolve().parents[2]
REPO = SD.parents[1]
R = REPO / "experiments/reasoning"
sys.path.insert(0, str(R))
from evaluation.cuad import CUAD_CATEGORIES, _doc_key, canonical_clause_type, load_cuad_gold, official_task_counts  # noqa: E402
from runner import Doc, Query  # noqa: E402

NAME = "cuad"
OUT = SD / "out" / "views" / "cuad"
QUALITY = "F1"

CLAUSES = [k for k, _, _ in CUAD_CATEGORIES]
GROUPS = {"1 names and dates at the start": ["document_name", "parties", "agreement_date"],
          "2 dates and durations": ["effective_date", "expiration_date", "renewal_term", "notice_to_terminate_renewal",
                                    "warranty_duration"],
          "3 governing law": ["governing_law"]}
GROUPS["4 yes/no clauses"] = [k for k in CLAUSES if k not in sum(GROUPS.values(), [])]
GROUP_OF = {k: g for g, ks in GROUPS.items() for k in ks}

PROMPT = (
    "Given the following contract text:\n\n{text}\n\n"
    "Extract the text spans (if they exist) for this one category.\n\n{name}: {definition}\n\n"
    "Return text_spans: a list of the matching text spans, each copied verbatim from the contract as a separate list "
    "item (do not join several spans into one string). If the category is not present or cannot be determined, "
    "return an empty list.")
# Tried and set aside (2026-12-05): asking groups 2-3 for the whole sentence raised full-text F1 on five of six clauses
# but dropped effective_date (short-date gold); all clauses keep this prompt. Those runs: OUT/runs_prompt_v2_whole_sentence/.
# Four group-2 clauses have whole-sentence gold answers (median 30-48 words) while the base prompt drew short phrases
# (median 8-27 words), failing the official Jaccard >= 0.5 match. From 2026-12-08 these clauses ask for the whole sentence
# (Effective Date is left out: its gold is a short date). Earlier gemini-3.8-flash runs:
# OUT/superseded/runs_gemini-3.8-flash_<clause>_short_prompt/.
WHOLE_SENTENCE = {"expiration_date": ("\n\nFor this category, copy the whole sentence that states the term or expiration (for example, the "
                  "sentence that says when the agreement commences and how long it remains in effect), not only the date "
                  "or duration."),
                  **{k: ("\n\nFor this category, copy the whole sentence or sentences that state it, not only the "
                         "date, duration or notice period.")
                     for k in ("renewal_term", "notice_to_terminate_renewal", "warranty_duration")}}
SCHEMA = {"type": "object", "properties": {"text_spans": {"type": "array", "items": {"type": "string"}}},
          "required": ["text_spans"], "additionalProperties": False}


def definitions():
    """{clause key: (display name, definition)} from the 41 numbered lines of pipelines/cuad.yaml."""
    import yaml
    prompt = yaml.safe_load(open(R / "pipelines/cuad.yaml"))["operations"][0]["prompt"]
    out = {}
    for m in re.finditer(r"(?m)^\s*\d{1,2}\.\s*([^:\n]+):\s*(.+)$", prompt):
        out[canonical_clause_type(m.group(1).strip())[0]] = (m.group(1).strip(), re.sub(r"\s+", " ", m.group(2)).strip())
    assert sorted(out) == sorted(CLAUSES)
    return out


DEFS = definitions()


def key_of(name):
    """The scorer's document key, after stripping accents (one CSV filename stores an accent decomposed)."""
    return _doc_key("".join(ch for ch in unicodedata.normalize("NFKD", name) if not unicodedata.combining(ch)))


def chars_per_token(docs):
    """{contract key: characters per cl100k token}, cached in OUT/data/chars_per_token.json."""
    path = OUT / "data" / "chars_per_token.json"
    if path.exists():
        return json.load(open(path))
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    cpt = {d.key: len(d.text) / max(1, len(enc.encode(d.text, disallowed_special=()))) for d in docs}
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cpt, open(path, "w"), indent=1)
    return cpt


def docs(n):
    order = sorted((Doc(key_of(d["name"]), d["document"]) for d in json.load(open(R / "data/test/cuad.json"))), key=lambda d: d.key)
    cpt = chars_per_token(order)
    random.Random(0).shuffle(order)
    for d in order:
        d.cpt = cpt[d.key]
    return order[:n]


def queries(spec):
    """spec: clause keys, "group:1".."group:4", or "all"."""
    keys = []
    for s in spec:
        keys += CLAUSES if s == "all" else next(v for g, v in GROUPS.items() if g[0] == s[6:]) if s.startswith("group:") else [s]
    return [Query(k, DEFS[k][0], DEFS[k][1],
                  lambda doc, k=k: (k, f"Passages of the contract containing the {DEFS[k][0]} provision: {DEFS[k][1]}"),
                  lambda text, doc, k=k: PROMPT.format(text=text, name=DEFS[k][0], definition=DEFS[k][1])
                  + WHOLE_SENTENCE.get(k, ""),
                  SCHEMA, GROUP_OF[k]) for k in dict.fromkeys(keys)]


_GOLD = {}


def gold(doc, query):
    if not _GOLD:
        _GOLD.update(csv=load_cuad_gold(R / "data/CUAD-master_clauses.csv"),
                     offsets=json.load(open(OUT / "data" / "gold_offsets_csv.json"))["spans"])
    keys = _GOLD["csv"]
    k = doc.key if doc.key in keys else next(x for x in keys if x.startswith(doc.key) or doc.key.startswith(x))
    # One target per CSV answer; every place the answer string occurs in the contract is an alternative.
    return keys[k][query.key], [[[tuple(o)] for o in a["occurrences"]] for a in _GOLD["offsets"][k][query.key]]


def score(query, answers, parsed):
    preds = list(dict.fromkeys(s for s in (parsed or {}).get("text_spans", []) if isinstance(s, str) and s != ""))
    tp, fp, fn = official_task_counts(answers, preds, parties=(query.key == "parties"))
    g, p = bool(answers), bool(preds)       # presence: is the clause there / did the model find one (for Filter)
    return {"tp": tp, "fp": fp, "fn": fn, "present_tp": g and p, "present_fp": p and not g, "present_fn": g and not p,
            "present_tn": not g and not p}


def quality(c):
    d = 2 * c["tp"] + c["fp"] + c["fn"]
    return 2 * c["tp"] / d if d else None
