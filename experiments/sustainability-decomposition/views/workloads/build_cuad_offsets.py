"""Build the CUAD evidence offsets from the official ground truth, CUAD-master_clauses.csv.

    python views/workloads/build_cuad_offsets.py

For every contract of the cuad workload (experiments/reasoning/data/test/cuad.json) and every clause type, each gold
answer string of the CSV (split on "<omitted>", exactly as load_cuad_gold splits it for scoring) is located in the
contract text. The result is one target per scored answer, so evidence counts line up with the F1 counts.

Matching, in order; the first tier that finds the answer wins, and every occurrence of that tier is kept:
  exact       the answer string as it is
  whitespace  same words, any run of whitespace between them (the CSV collapses line breaks)
  loose       also curly/straight quotes and dash variants treated as equal (mapping keeps character positions)
An answer found by no tier is listed under "unmatched" and kept with no occurrences.

Writes OUT/data/gold_offsets_csv.json:
  {"source", "method", "counts",
   "spans": {doc key: {clause key: [{"answer": str, "match": tier or null, "occurrences": [[start, end], ...]}]}},
   "unmatched": [{"doc", "clause", "answer"}]}
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import cuad as W  # noqa: E402
from evaluation.cuad import load_cuad_gold  # noqa: E402

CSV = W.R / "data/CUAD-master_clauses.csv"
CONTRACTS = W.R / "data/test/cuad.json"
DEST = W.OUT / "data" / "gold_offsets_csv.json"

# One character to one character, so positions in the folded text are positions in the original.
FOLD = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
                      "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
                      "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
                      "−": "-", " ": " "})


def words_pattern(answer):
    words = answer.split()
    return re.compile(r"\s+".join(map(re.escape, words))) if words else None


def locate(answer, text, folded):
    """(tier, [[start, end], ...]) for the first tier that finds the answer, else (None, [])."""
    hits = [[m.start(), m.end()] for m in re.finditer(re.escape(answer), text)] if answer else []
    if hits:
        return "exact", hits
    rx = words_pattern(answer)
    if rx is None:
        return None, []
    hits = [[m.start(), m.end()] for m in rx.finditer(text)]
    if hits:
        return "whitespace", hits
    rx = words_pattern(answer.translate(FOLD))
    hits = [[m.start(), m.end()] for m in rx.finditer(folded)]
    return ("loose", hits) if hits else (None, [])


def main():
    gold = load_cuad_gold(CSV)
    spans, unmatched, tiers, multi = {}, [], Counter(), 0
    for d in json.load(open(CONTRACTS)):
        doc = W.key_of(d["name"])
        key = doc if doc in gold else next(x for x in gold if x.startswith(doc) or doc.startswith(x))
        text = d["document"]
        folded = text.translate(FOLD)
        out = spans[key] = {}
        for clause in W.CLAUSES:
            out[clause] = []
            for answer in gold[key][clause]:
                tier, hits = locate(answer, text, folded)
                out[clause].append({"answer": answer, "match": tier, "occurrences": hits})
                tiers[tier or "unmatched"] += 1
                multi += len(hits) > 1
                if tier is None:
                    unmatched.append({"doc": key, "clause": clause, "answer": answer})
    counts = {"contracts": len(spans), "answers": sum(tiers.values()), **tiers, "answers_with_several_occurrences": multi}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps({
        "source": "experiments/reasoning/data/CUAD-master_clauses.csv located in experiments/reasoning/data/test/cuad.json",
        "method": "build_cuad_offsets.py: exact, then whitespace-insensitive, then quote/dash-folded match; "
                  "every occurrence of the winning tier is kept as an alternative",
        "counts": counts, "spans": spans, "unmatched": unmatched}, ensure_ascii=False))
    print(json.dumps(counts, indent=1))
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()
