"""Shared pieces of the four Sustainability workloads for views/runner.py (emissions, assurance, materials, targets).

Not a workload itself: runner.py loads a workload by name, and nothing enumerates this folder.

What every Sustainability adapter does the same way:
  documents  the 100 test reports of the workload's own test source file, in that file's order; no filter
             (the old test100 runs of emissions and assurance read only the 97 reports their LLM filter passed;
             the view framework has no filter, so the other 3 are read too)
  operator   the workload's map prompt, read from its DocETL pipeline YAML so the two never drift apart, with
             {{ input.tot_text_raw }} replaced by the view text; the model answers with a strict JSON schema that
             mirrors the map's output schema. Ops after the map (the targets reduce) are not run: they regroup
             answers across reports and add nothing per report
  cpt        characters per cl100k token of each report, as in new_workloads/test100_*.py chars_per_token
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

SD = Path(__file__).resolve().parents[2]          # experiments/sustainability-decomposition
REPO = SD.parents[1]
R = REPO / "experiments/reasoning"
PLACEHOLDER = "{{ input.tot_text_raw }}"


def module(path, name):
    """Load a Python file (an evaluator or a frozen scorer) as a module, once."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def map_prompt(pipeline_yaml, op_name):
    """The prompt template of one map operation; it must contain the document placeholder exactly once."""
    ops = {op["name"]: op for op in yaml.safe_load(open(pipeline_yaml))["operations"]}
    prompt = ops[op_name]["prompt"]
    assert ops[op_name]["type"] == "map" and prompt.count(PLACEHOLDER) == 1, (pipeline_yaml, op_name)
    return prompt


def fill(template, text):
    """str.replace, not str.format: the prompts contain literal braces."""
    return template.replace(PLACEHOLDER, text)


def source_rows(path):
    return json.load(open(path))


def cpt_table(rows, out):
    """{report id (str): characters per cl100k token}, cached in out/data/chars_per_token.json."""
    path = out / "data" / "chars_per_token.json"
    if path.exists():
        saved = json.load(open(path))
        if set(saved) == {str(r["id"]) for r in rows}:
            return saved
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    cpt = {str(r["id"]): len(r["tot_text_raw"] or "") / max(1, len(enc.encode(r["tot_text_raw"] or "", disallowed_special=())))
           for r in rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cpt, open(path, "w"), indent=1)
    return cpt


def make_docs(rows, out, n):
    from runner import Doc
    cpt = cpt_table(rows, out)
    return [Doc(str(r["id"]), r["tot_text_raw"] or "", cpt[str(r["id"])]) for r in rows[:n]]


def spans(text, items):
    """[(start, end)] of audit spans, checked against the report text (new_workloads/evidence._check)."""
    out = []
    for s in items:
        a, b = int(s["start"]), int(s["end"])
        assert 0 <= a < b <= len(text), (a, b)
        quoted = s.get("text", s.get("quote"))
        if quoted is not None:
            assert text[a:b] == quoted, (a, b)
        out.append((a, b))
    return out


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None


def strings(value):
    """A list of non-empty strings from a model field, dropping anything else (never raises)."""
    return [v for v in value if isinstance(v, str) and v.strip()] if isinstance(value, list) else []
