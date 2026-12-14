"""Run the view menu (menu.py) on any workload: one runner for every dataset.

  P=.venv/bin/python; S=experiments/sustainability-decomposition/views/runner.py
  $P -B $S <workload> estimate --docs 100 --runs 1                      free: calls, tokens and USD per view
  $P -B $S <workload> propose  --execute --max-usd 1                    one LLM call per query and regex kind
  $P -B $S <workload> score    --docs 100 --execute --max-usd 8         Jev scores every chunk, once per (query, document)
  $P -B $S <workload> run      --docs 100 --runs 1 --execute --max-usd 25
  $P -B $S <workload> report                                            free: regret, evidence, kept text, cost

Paid phases refuse to start without --execute and --max-usd. Every model response is cached on disk, so a rerun or a
resumed run costs nothing. Outputs go to the workload's OUT folder:
  patterns.json, headings.json, jev/<query>.json, runs/<query>/<view>[@n]/{summary,per_doc}.json, cache/, report.md
Raw Jev responses of `score` are cached in out/jev_cache/<workload>/ (diskcache, pickled values).

A workload is a module in workloads/ with:
  NAME, OUT (Path), QUALITY (name of the score)
  docs(n) -> [Doc]                           the first n documents of a fixed order; a paged document puts its page
                                             start offsets in Doc.fields["page_starts"] (Section view extents)
  queries(spec) -> [Query]                   spec: list of query keys, "all", or whatever the workload accepts
  gold(doc, query) -> (answers, targets)     answers go to score(); targets go to menu.evidence_kept
  score(query, answers, parsed) -> {count: number}   additive over documents; parsed is the model's JSON, or None
  quality(counts) -> float or None           the end-to-end score from summed counts
"""
import argparse
import hashlib
import importlib
import json
import statistics as st
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import menu  # noqa: E402

DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"
MODEL = DEFAULT_MODEL            # set with --model
# USD per million input / output tokens (new_workloads/test100_materials.py MODEL_RATES)
MODEL_RATES = {"gemini/gemini-3.5-flash-lite": (0.30, 2.50), "gemini/gemini-3.8-flash": (0.75, 3.75)}
JEV_PRICE = 0.042 / 1e6          # USD per Jev input token; output is free (docetl/retrieval/jev_backend.py)
JEV_TOKENS_PER_BYTE = 0.26       # estimate only: Jev input tokens per request byte, from the emissions ledger
JEV_CACHE = HERE.parent / "out" / "jev_cache"   # raw Jev responses: jev_cache/<workload>/.cache/docetl/llm/cache.db
MIN_ANSWERS = 15                # fewer reference answers than this: the score is too noisy to pool (rule_table/compile.py)


@dataclass
class Doc:
    key: str
    text: str
    cpt: float = 4.0             # characters per cl100k token of this document
    fields: dict = field(default_factory=dict)   # per-document values a query may put in its prompt (e.g. fiscal_year)


@dataclass
class Query:
    key: str
    name: str                    # short name of what is asked
    description: str             # its definition (reports and answer-pattern measurements; not the regex proposals)
    jev_target: Callable         # doc -> (name, description) of what Jev scores chunks for
    prompt: Callable             # (view text, doc) -> operator prompt
    schema: dict                 # JSON schema of the operator output
    group: str = ""              # for pooled rows in the report


def load(name):
    sys.path.insert(0, str(HERE / "workloads"))
    return importlib.import_module(name)


def jdump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1, ensure_ascii=False)


def usd(tokens_in, tokens_out):
    rates = MODEL_RATES[MODEL]
    return (tokens_in * rates[0] + tokens_out * rates[1]) / 1e6


def runs_dir(W):
    """Runs of the default model live in runs/, of any other model in runs_<model>/."""
    return W.OUT / ("runs" if MODEL == DEFAULT_MODEL else "runs_" + MODEL.split("/")[-1])


# ---- cached, metered model call ----------------------------------------------------------------------------------
class Meter:
    """Adds up new spend across threads and stops the run when it passes max_usd."""

    def __init__(self, max_usd):
        self.lock, self.max_usd, self.usd, self.failed = threading.Lock(), max_usd, 0.0, 0

    def add(self, usage):
        with self.lock:
            self.usd += usd(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            if self.usd > self.max_usd:
                raise RuntimeError(f"--max-usd {self.max_usd} exceeded (${self.usd:.3f}); stopping")


def llm_json(prompt, schema, salt, cache_dir, meter, completion_fn=None):
    """One cached LLM call -> (parsed dict or None, usage). Cached by (model, prompt, salt); salt = run index."""
    path = cache_dir / (hashlib.sha256(json.dumps([MODEL, prompt, salt, 0.0]).encode()).hexdigest() + ".json")
    if path.exists():
        saved = json.load(open(path))
        return saved["parsed"], saved["usage"]
    if completion_fn is None:
        import os
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env", override=True)
        import litellm

        def completion_fn(p):
            r = litellm.completion(model=MODEL, messages=[{"role": "user", "content": p}], temperature=0.0, timeout=600,
                                   num_retries=3, response_format={"type": "json_schema", "json_schema": {
                                       "name": "out", "strict": True, "schema": schema}})
            return r.choices[0].message.content, r.usage.model_dump()
    try:
        content, usage = completion_fn(prompt)
        parsed = json.loads(content)
    except RuntimeError:
        raise
    except Exception as exc:
        meter.failed += 1
        return None, {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    jdump({"parsed": parsed, "usage": usage}, path)
    meter.add(usage)
    return parsed, usage


# ---- artefacts ---------------------------------------------------------------------------------------------------
# Regex artefacts: one LLM call per query, from the query alone (never a document or a label). view.needs -> (file, prompt)
REGEX_KINDS = {"pattern": ("patterns.json", menu.PATTERN_PROMPT), "heading": ("headings.json", menu.HEADING_PROMPT)}


class _Slots(dict):
    """Per-document fields of an operator prompt, each shown as a [name] placeholder."""
    def __missing__(self, key):
        return f"[{key}]"


def task_text(q):
    """The operator prompt of a query with no document in it: the only thing a regex proposal reads about the query."""
    return q.prompt("[the document]", Doc("", "", fields=_Slots()))


def propose(W, queries, kinds, max_usd, completion_fn=None, examples=(0, 0)):
    """The regex of each kind (keyword pattern, heading) for each query, saved in that kind's file with the task text
    it was proposed for. A query is proposed again when its operator prompt or its example documents have changed.
    examples = (n, draw): also show the proposer the n documents of W.example_docs(n, draw), which must not be among
    the documents the views are scored on. (0, 0) shows none."""
    meter = Meter(max_usd)
    shown = W.example_docs(*examples) if examples[0] else []
    names = [name for name, _ in shown]
    for kind in kinds:
        file, template = REGEX_KINDS[kind]
        path = W.OUT / file
        saved = json.load(open(path)) if path.exists() else {"model": MODEL, "patterns": {}}
        for q in queries:
            task = task_text(q)
            old = saved["patterns"].get(q.key, {})
            if old.get("task") == task and old.get("examples", []) == names:
                continue
            prompt = template.format(task=task, examples=menu.examples_text(shown))
            for _ in range(3):      # a failed or malformed response is not cached, so asking again is a new call
                parsed, usage = llm_json(prompt, menu.PATTERN_SCHEMA, 0, W.OUT / "cache", meter, completion_fn)
                if parsed is not None:
                    break
            else:
                raise SystemExit(f"{kind} proposal for {q.key} failed 3 times: {usage}")
            frags = [f for f in (parsed or {}).get("fragments", []) if isinstance(f, str) and f.strip()]
            rx, dropped = menu.compile_fragments(frags)
            saved["patterns"][q.key] = {"task": task, "examples": names, "fragments": frags, "dropped_invalid": dropped, "usage": usage, "empty": rx is None}
            jdump(saved, path)
            print(f"{kind:<8} {q.key:<36} {len(frags)} fragments, dropped {len(dropped)}")
    print(f"new spend ${meter.usd:.4f}")


def score(W, queries, docs, max_usd, backend=None):
    """Jev scores of every chunk of every document, per query, saved in jev/<query>.json. Resumable per query."""
    if backend is None:
        import os
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env", override=True)
        # Raw Jev responses go to one folder per workload (docetl reads this before its cache module is imported).
        os.environ["DOCETL_HOME_DIR"] = str(JEV_CACHE / W.NAME)
        sys.path.insert(0, str(REPO))
        from docetl.retrieval.jev_backend import JevRetrievalBackend
        backend = JevRetrievalBackend(bypass_cache=False, max_concurrency=16)
    for q in queries:
        path = W.OUT / "jev" / f"{q.key}.json"
        saved = json.load(open(path)) if path.exists() else {}
        todo = [d for d in docs if d.key not in saved]
        if not todo:
            continue
        with ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(lambda d: menu.score_document(d.text, d.cpt, q.jev_target(d), backend), todo))
        saved.update({d.key: r for d, r in zip(todo, res)})
        jdump(saved, path)
        print(f"{q.key:<36} {len(todo)} docs  jev total ${backend.cost:.4f}", flush=True)
        if backend.cost > max_usd:
            raise RuntimeError(f"--max-usd {max_usd} exceeded on Jev scoring")


def artefacts(W, view, q):
    """What the view needs for this query: None, a compiled regex, or {doc key: Jev scores}."""
    if view.needs in REGEX_KINDS:
        path = W.OUT / REGEX_KINDS[view.needs][0]
        if not path.exists() or q.key not in json.load(open(path))["patterns"]:
            raise SystemExit(f"{view.name} needs a {view.needs} regex for {q.key}: run `propose` first")
        return menu.compile_fragments(json.load(open(path))["patterns"][q.key]["fragments"])[0]
    if view.needs == "jev":
        path = W.OUT / "jev" / f"{q.key}.json"
        if not path.exists():
            raise SystemExit(f"{view.name} needs Jev scores for {q.key}: run `score` first")
        return json.load(open(path))
    return None


def cut(view, doc, art):
    if view.needs == "jev":
        art = art[doc.key]
    elif view.needs == "heading":
        art = (art, doc.fields.get("page_starts"))
    return menu.merge(view.cut(doc.text, doc.cpt, art))


# ---- run ---------------------------------------------------------------------------------------------------------
def run_view(W, q, view, n, docs, meter, completion_fn=None):
    """The operator on one view of every document, for one query. Saved under runs/<query>/<view>[@n]/. Resumable.

    A document whose view is empty gets no model call and an empty output (as in stage2_sweep).
    """
    name = view.name + ("" if n == 0 else f"@{n + 1}")
    out = runs_dir(W) / q.key / name
    if (out / "summary.json").exists():
        return json.load(open(out / "summary.json"))
    art = artefacts(W, view, q)

    def one(d):
        iv = cut(view, d, art)
        answers, targets = W.gold(d, q)
        parsed, usage = None, {}
        for _ in range(3 if iv else 0):      # a failed call is not cached, so asking again is a new call
            parsed, usage = llm_json(q.prompt(menu.view_text(d.text, iv), d), q.schema, n, W.OUT / "cache", meter, completion_fn)
            if parsed is not None:
                break
        chars = sum(b - a for a, b in iv)
        return {"doc": d.key, "share": chars / max(1, len(d.text)), "tokens": chars / d.cpt, "empty": not iv,
                "failed": bool(iv) and parsed is None, "counts": W.score(q, answers, parsed),
                "evidence": list(menu.evidence_kept(targets, iv)), "output": parsed,
                "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, docs))
    counts = defaultdict(float)
    for r in rows:
        for k, v in r["counts"].items():
            counts[k] += v
    kept, total = (sum(r["evidence"][i] for r in rows) for i in (0, 1))
    tin, tout = (sum(r[k] for r in rows) for k in ("prompt_tokens", "completion_tokens"))
    summary = {"workload": W.NAME, "query": q.key, "group": q.group, "view": name, "model": MODEL, "docs": len(docs),
               "quality": W.quality(counts), "counts": dict(counts),
               "evidence_kept": kept, "evidence_total": total, "evidence_recall": kept / total if total else None,
               "kept_share_median": round(st.median(r["share"] for r in rows), 4),
               "kept_tokens_total": round(sum(r["tokens"] for r in rows)),
               "doc_tokens_total": round(sum(len(d.text) / d.cpt for d in docs)),
               "selection_tokens": sum(art[d.key].get("input_tokens", 0) for d in docs) if view.needs == "jev" else 0,
               "records_empty_view": sum(r["empty"] for r in rows), "failed_calls": sum(r["failed"] for r in rows),
               "llm_calls": sum(not r["empty"] for r in rows), "prompt_tokens": tin, "completion_tokens": tout,
               "llm_cost": usd(tin, tout), "wall_seconds": round(time.perf_counter() - started, 1)}
    jdump(summary, out / "summary.json")
    jdump({r["doc"]: {k: r[k] for k in ("counts", "share", "tokens", "evidence", "empty", "output")} for r in rows},
          out / "per_doc.json")
    return summary


def run(W, queries, views, runs, docs, max_usd, completion_fn=None):
    meter = Meter(max_usd)
    for q in queries:
        for v in views:
            for n in range(runs):
                s = run_view(W, q, menu.VIEWS[v], n, docs, meter, completion_fn)
                f = lambda x: "n/a" if x is None else format(x, ".3f")  # noqa: E731
                print(f"{q.key:<34} {s['view']:<16} {W.QUALITY} {f(s['quality'])}  evidence {f(s['evidence_recall'])}  "
                      f"kept {s['kept_share_median']:.1%}  calls {s['llm_calls']}  new spend ${meter.usd:.3f}", flush=True)


# ---- estimate (free) ---------------------------------------------------------------------------------------------
def estimate(W, queries, views, runs, docs, assume_share, out_tokens):
    """Calls, input tokens and USD per view. Kept text is measured where the view's artefact exists, else assumed."""
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    print(f"{W.NAME}: {len(queries)} queries x {len(docs)} documents x {runs} run(s). Prices: {MODEL} ${MODEL_RATES[MODEL][0]}/M in, "
          f"${MODEL_RATES[MODEL][1]}/M out (assumed {out_tokens} output tokens per call); Jev ${JEV_PRICE * 1e6:.3f}/M in.")
    print("| step | calls | input tokens (M) | USD | kept text |\n|---|---|---|---|---|")
    total = 0.0
    for v in views:
        view, calls, tin, basis = menu.VIEWS[v], 0, 0.0, "measured"
        for q in queries:
            try:
                art = artefacts(W, view, q)
            except SystemExit:
                art, basis = None, f"ASSUMED {assume_share:.0%} of each document"
            for d in docs:
                if view.needs and art is None:
                    kept = assume_share * len(d.text) / d.cpt
                else:
                    kept = sum(b - a for a, b in cut(view, d, art)) / d.cpt
                calls += runs * (kept > 0)
                tin += runs * (kept > 0) * (kept + len(enc.encode(q.prompt("", d), disallowed_special=())))
        cost = usd(tin, calls * out_tokens)
        total += cost
        print(f"| operator on {v} | {calls} | {tin / 1e6:.2f} | {cost:.2f} | {basis} |")
    for kind, (file, _) in REGEX_KINDS.items():
        if any(menu.VIEWS[v].needs == kind for v in views):
            saved = json.load(open(W.OUT / file))["patterns"] if (W.OUT / file).exists() else {}
            n = sum(saved.get(q.key, {}).get("task") != task_text(q) for q in queries)
            cost = usd(n * 700, n * 150)
            total += cost
            print(f"| {kind} regex proposal (not yet done) | {n} | {n * 700 / 1e6:.3f} | {cost:.2f} | |")
    if any(menu.VIEWS[v].needs == "jev" for v in views):
        req, byt = 0, 0
        for q in queries:
            path = W.OUT / "jev" / f"{q.key}.json"
            done = json.load(open(path)) if path.exists() else {}
            for d in docs:
                if d.key not in done:
                    bounds = menu.chunk_bounds(d.text, d.cpt)
                    plan = menu.jev_plan(d.text, bounds, q.jev_target(d))
                    req += len(plan)
                    byt += sum(menu.wire(menu.jev_payload(d.text, bounds, a, b, q.jev_target(d))) for a, b in plan)
        cost = byt * JEV_TOKENS_PER_BYTE * JEV_PRICE
        total += cost
        print(f"| Jev scoring (not yet done) | {req} | {byt * JEV_TOKENS_PER_BYTE / 1e6:.2f} | {cost:.2f} | |")
    print(f"| total | | | {total:.2f} | |")


# ---- report (free) -----------------------------------------------------------------------------------------------
def report(W):
    runs = defaultdict(lambda: defaultdict(list))
    for p in sorted(runs_dir(W).glob("*/*/summary.json")):
        s = json.load(open(p))
        runs[s["query"]][s["view"].split("@")[0]].append(s)
    f = lambda x, fm=".3f": "n/a" if x is None else format(x, fm)  # noqa: E731
    mean_counts = lambda ss: {k: sum(s["counts"].get(k, 0) for s in ss) / len(ss) for k in ss[0]["counts"]}  # noqa: E731
    rows = []
    for query, byv in runs.items():
        if "full" not in byv:
            continue
        full = byv["full"]
        for view, vs in byv.items():
            if view == "full":
                continue
            sel_usd = vs[0]["selection_tokens"] * JEV_PRICE if menu.VIEWS[view].needs == "jev" else 0.0
            rows.append({"query": query, "group": vs[0]["group"], "view": view, "runs": len(vs), "answers": vs[0]["evidence_total"],
                         "counts": mean_counts(vs), "full_counts": mean_counts(full),
                         "sd": st.stdev([s["quality"] or 0 for s in vs]) if len(vs) > 1 else None,
                         "evidence": vs[0]["evidence_recall"], "share": vs[0]["kept_share_median"],
                         "tokens": (vs[0]["selection_tokens"] + vs[0]["kept_tokens_total"]) / vs[0]["doc_tokens_total"],
                         "cost": (st.mean(s["llm_cost"] for s in vs) + sel_usd) / max(1e-12, st.mean(s["llm_cost"] for s in full))})
    L = [f"# {W.NAME}: views report", "",
         f"One row per (query, view). Quality = {W.QUALITY} over the documents, from counts averaged over the runs. "
         "Regret = full-text quality minus the view's quality, same documents. Evidence = share of reference answers whose "
         "evidence span lies fully inside the kept text. Kept share = median over documents of kept characters / document "
         "characters. Token multiple = (selection tokens + kept tokens) / document tokens. Cost multiple = (operator USD + "
         "Jev scoring USD) / full-text operator USD. sd = standard deviation of quality over runs (n/a with one run).", "",
         f"| group | query | view | runs | answers | full-text {W.QUALITY} | view {W.QUALITY} | regret | sd | evidence | kept share | token multiple | cost multiple |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def scores(r):
        fq, vq = W.quality(r["full_counts"]), W.quality(r["counts"])
        return f"{f(fq)} | {f(vq)} | {f(None if fq is None or vq is None else fq - vq)}"
    for r in sorted(rows, key=lambda r: (str(r["group"]), r["query"], r["view"])):
        few = f" (<{MIN_ANSWERS})" if r["answers"] < MIN_ANSWERS else ""
        L.append(f"| {r['group']} | {r['query']} | {r['view']} | {r['runs']} | {r['answers']}{few} | {scores(r)} | {f(r['sd'])} | "
                 f"{f(r['evidence'])} | {r['share']:.1%} | {r['tokens']:.2f} | {r['cost']:.2f} |")
    L += ["", f"## Pooled per group", "",
          f"One row per (group, view): counts summed over the group's queries that have at least {MIN_ANSWERS} reference answers.", "",
          f"| group | view | queries pooled | answers | full-text {W.QUALITY} | view {W.QUALITY} | regret | evidence |", "|---|---|---|---|---|---|---|---|"]
    pools = defaultdict(list)
    for r in rows:
        if r["answers"] >= MIN_ANSWERS:
            pools[(str(r["group"]), r["view"])].append(r)
    for (g, view), rs in sorted(pools.items()):
        pooled = {k: {c: sum(r[k].get(c, 0) for r in rs) for c in rs[0][k]} for k in ("counts", "full_counts")}
        answers = sum(r["answers"] for r in rs)
        L.append(f"| {g} | {view} | {len(rs)} | {answers} | {scores(pooled)} | "
                 f"{sum((r['evidence'] or 0) * r['answers'] for r in rs) / answers:.3f} |")
    (W.OUT / ("report.md" if MODEL == DEFAULT_MODEL else f"report_{MODEL.split('/')[-1]}.md")).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    ap.add_argument("phase", choices=["estimate", "propose", "score", "run", "report"])
    ap.add_argument("--queries", nargs="*", default=["all"])
    ap.add_argument("--views", nargs="*", default=list(menu.VIEWS), choices=list(menu.VIEWS))
    ap.add_argument("--docs", type=int, default=100)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODEL_RATES), help="operator model (regex proposals always use the default)")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--example-docs", type=int, default=0, help="propose: number of example documents shown to the regex proposer")
    ap.add_argument("--example-draw", type=int, default=0, help="propose: which draw of example documents")
    ap.add_argument("--execute", action="store_true", help="required for any phase that calls a model")
    ap.add_argument("--assume-share", type=float, default=0.15, help="estimate: kept share of a view whose artefact is not built yet")
    ap.add_argument("--out-tokens", type=int, default=80, help="estimate: assumed output tokens per operator call")
    a = ap.parse_args()
    if a.phase in ("propose", "score", "run") and not (a.execute and a.max_usd > 0):
        sys.exit(f"`{a.phase}` calls a paid model: pass --execute and --max-usd > 0. Nothing was run.")
    W = load(a.workload)
    if a.phase != "propose":
        MODEL = a.model
    if a.phase == "report":
        report(W)
    elif a.phase == "propose":
        propose(W, W.queries(a.queries), [k for k in REGEX_KINDS if any(menu.VIEWS[v].needs == k for v in a.views)], a.max_usd,
                examples=(a.example_docs, a.example_draw))
    elif a.phase == "score":
        score(W, W.queries(a.queries), W.docs(a.docs), a.max_usd)
    elif a.phase == "run":
        run(W, W.queries(a.queries), a.views, a.runs, W.docs(a.docs), a.max_usd)
    else:
        estimate(W, W.queries(a.queries), a.views, a.runs, W.docs(a.docs), a.assume_share, a.out_tokens)
