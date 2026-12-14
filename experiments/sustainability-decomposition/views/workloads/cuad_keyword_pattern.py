"""Hit rate and kept text of the Keyword window's own regex on CUAD, measured like cuad_answer_pattern.py.

The keyword regex is the one the window_500 view uses (OUT/patterns.json, proposed by gemini-3.5-flash-lite from the
query alone). No model call: this only scans the 100 test contracts.
  hit rate   share of answers the regex matches somewhere inside (first occurrence of each answer)
  kept       share of a contract kept by a +-500-token window around every match (menu.window), median over the
             contracts with an answer (also over all 100 contracts)

  .venv/bin/python -B experiments/sustainability-decomposition/views/workloads/cuad_keyword_pattern.py
Output: OUT/data/keyword_pattern.json
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import cuad as W  # noqa: E402
import menu  # noqa: E402


def main():
    spans = json.load(open(W.OUT / "data" / "gold_offsets_csv.json"))["spans"]
    saved = json.load(open(W.OUT / "patterns.json"))
    docs = W.docs(100)
    key_of = {d.key: next(k for k in spans if k.startswith(d.key) or d.key.startswith(k)) for d in docs}
    out = {"model": saved["model"], "source": "patterns.json", "clauses": {}}
    for q in W.queries(["all"]):
        rx, _ = menu.compile_fragments(saved["patterns"][q.key]["fragments"])
        bearing = [d for d in docs if spans[key_of[d.key]][q.key]]
        hits = n = 0
        kept = []
        for d in bearing:
            for g in spans[key_of[d.key]][q.key]:
                s, e = g["occurrences"][0]
                hits += bool(rx and rx.search(d.text[s:e]))
                n += 1
            kept.append(sum(b - a for a, b in menu.window(d.text, d.cpt, rx)) / len(d.text))
        kept_all = [sum(b - a for a, b in menu.window(d.text, d.cpt, rx)) / len(d.text) for d in docs]
        hit, k = (hits / n if n else None), (st.median(kept) if kept else None)
        out["clauses"][q.key] = {"name": q.name, "answers": n, "hit_rate": hit, "kept_median_answer_contracts": k,
                                 "kept_median_all_contracts": st.median(kept_all)}
        print(f"{q.key:<36} answers {n:>3}  hit {hit:.0%}  kept {k:.1%}" if n else f"{q.key:<36} no answers")
    (W.OUT / "data" / "keyword_pattern.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
