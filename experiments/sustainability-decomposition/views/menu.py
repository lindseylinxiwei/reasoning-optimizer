"""The view menu: every way of cutting a document down before the model reads it, defined once.

A view maps a document to merged character intervals [[start, end], ...] that are kept. Views never see labels.
Each view has ONE fixed parameter, set here and nowhere else. Names parse with rule_table/schema.view_spec.

  full            the whole document (fallback, and the reference for quality regret)
  head_1000       the first 1,000 tokens
  window_500      every match of the query's keyword pattern, +-500 tokens       needs: one pattern per query
  chunkjev_t0.5   every 500-token chunk Jev scores >= 0.5                        needs: Jev scores per (query, document)
  section_n0      every section whose heading matches the query's heading regex,  needs: one heading regex per query
                  whole, no neighbouring section (sections.py; empty when no heading matches)

What a view needs (View.needs) tells the runner what to build first:
  ""         nothing
  "pattern"  one artefact per query, shared by all documents (one LLM call proposes the regex fragments)
  "heading"  like "pattern", but the regex names the section the answer sits in and is searched in headings only;
             the runner hands the cut (regex, page starts), page starts from Doc.fields["page_starts"] or None
  "jev"      one artefact per (query, document), with a selection cost (Jev scores every chunk)
A new view adds one View entry here and, if it needs a new artefact, one builder in runner.py.

No model calls and no file writes in this file.
"""
import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


def _load_jev_chunks():
    """docetl/retrieval/jev_chunks.py, loaded by path: importing the docetl package would load docetl's cache module,
    which fixes the cache folder (DOCETL_HOME_DIR) before a script sets it."""
    path = Path(__file__).resolve().parents[3] / "docetl" / "retrieval" / "jev_chunks.py"
    spec = importlib.util.spec_from_file_location("jev_chunks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


jc = _load_jev_chunks()     # chunking, the Jev request, scoring and selection; shared with jev_chunk_retrieve

HEAD_TOKENS = 1000
WINDOW_TOKENS = 500
JEV_THRESHOLD = 0.5
CHUNK_TOKENS = jc.CHUNK_TOKENS
SECTION_NEIGHBOURS = 0      # sections kept besides each matched one (DESIGN.md Q4: 1 doubles the text for 0-2.5 points)
SEPARATOR = "\n[...]\n"      # joins the kept pieces in the text the model reads


# ---- intervals ---------------------------------------------------------------------------------------------------
merge = jc.merge


def inside(span, intervals):
    return any(a <= span[0] and span[1] <= b for a, b in intervals)


def view_text(text, intervals):
    return SEPARATOR.join(text[a:b] for a, b in intervals)


def evidence_kept(targets, intervals):
    """(targets whose evidence the view keeps, targets).

    targets: one entry per credited answer; each is a list of alternative span groups [[(start, end), ...], ...].
    A target is kept when every span of at least one group lies fully inside the view (evidence.py's "recall_all").
    """
    return sum(any(all(inside(s, intervals) for s in group) for group in alts) for alts in targets), len(targets)


# ---- the cuts ----------------------------------------------------------------------------------------------------
def head(text, cpt, tokens=HEAD_TOKENS):
    return [[0, min(len(text), int(tokens * cpt))]] if text else []


def window(text, cpt, rx, tokens=WINDOW_TOKENS):
    """rx: compiled keyword pattern, or None when the proposal gave no usable fragment (empty view)."""
    if rx is None:
        return []
    w = int(tokens * cpt)
    return merge([(max(0, m.start() - w), min(len(text), m.end() + w)) for m in rx.finditer(text)])


def jev_threshold(saved, threshold=JEV_THRESHOLD):
    """saved: {"bounds": [[a, b], ...], "scores": [...]} from score_document."""
    return merge([list(saved["bounds"][i]) for i in jc.select(saved["scores"], threshold=threshold)])


@dataclass(frozen=True)
class View:
    name: str
    needs: str                 # "", "pattern", "heading" or "jev"
    cut: Callable              # (text, chars_per_token, artefact) -> intervals


VIEWS = {v.name: v for v in [
    View("full", "", lambda t, c, a: [[0, len(t)]] if t else []),
    View(f"head_{HEAD_TOKENS}", "", lambda t, c, a: head(t, c)),
    View(f"window_{WINDOW_TOKENS}", "pattern", lambda t, c, rx: window(t, c, rx)),
    View(f"chunkjev_t{JEV_THRESHOLD:g}", "jev", lambda t, c, saved: jev_threshold(saved)),
    View(f"section_n{SECTION_NEIGHBOURS}", "heading", lambda t, c, art: section(t, art[0], art[1])),
]}


def section(text, rx, page_starts):
    """rx: compiled heading regex, or None when the proposal gave no usable fragment (empty view)."""
    import sections        # here, not at the top: sections.py imports merge from this file
    return [] if rx is None else sections.section_view(text, rx, page_starts, SECTION_NEIGHBOURS)[0]


# ---- keyword pattern (artefact of window_500) --------------------------------------------------------------------
PATTERN_PROMPT = (
    "You are choosing a keyword search for a task on one document. A program will scan the document with a "
    "case-insensitive Python regular expression built from your fragments, and keep the text within 500 tokens of "
    "every match. Propose up to 12 regex fragments (Python re syntax, no flags, no lookbehind) that mark the places in "
    "the document where the answer to this task can be found. Prefer specific phrases and word stems over very "
    "common words, but do not miss common wordings.\n\n"
    "The task is the instruction below, which another model will receive once per document. A name in [square brackets] "
    "is a placeholder: [the document] stands for the document's text, and any other one is filled with that document's "
    "real value (for example a year), so it never appears in a document as written.\n\n"
    "--- Task ---\n{task}\n--- End of task ---\n\n{examples}"
    "Return JSON: {{\"fragments\": [\"...\", ...]}}.")
PATTERN_SCHEMA = {"type": "object", "properties": {"fragments": {"type": "array", "items": {"type": "string"}}},
                  "required": ["fragments"], "additionalProperties": False}


def compile_fragments(fragments):
    """Join regex fragments with '|'; a fragment that does not compile is dropped. Returns (regex or None, dropped)."""
    good, dropped = [], []
    for f in fragments:
        try:
            re.compile(f, re.IGNORECASE)
            good.append(f)
        except re.error:
            dropped.append(f)
    return (re.compile("|".join(f"(?:{f})" for f in good), re.IGNORECASE) if good else None), dropped


# ---- heading regex (artefact of section_n0) ----------------------------------------------------------------------
HEADING_PROMPT = (
    "You are choosing a heading search for a task on one document. A program has found the headings of the "
    "document (section titles, statement titles, numbered clause titles; not table-of-contents entries) and will keep "
    "the whole section under every heading that matches a case-insensitive Python regular expression built from your "
    "fragments. Body text is never searched. Propose up to 12 regex fragments (Python re syntax, no flags, no "
    "lookbehind) that match the title of the section in which the answer to this task is printed. Match the "
    "section's title, not words of the answer itself, and cover the usual variants of that title.\n\n"
    "The task is the instruction below, which another model will receive once per document. A name in [square brackets] "
    "is a placeholder: [the document] stands for the document's text, and any other one is filled with that document's "
    "real value (for example a year), so it never appears in a document as written.\n\n"
    "--- Task ---\n{task}\n--- End of task ---\n\n{examples}"
    "Return JSON: {{\"fragments\": [\"...\", ...]}}.")


def examples_text(docs):
    """The optional example-documents part of a regex proposal prompt ("" without examples): [(name, text), ...]."""
    if not docs:
        return ""
    head = (f"Below are {len(docs)} example documents of the kind the search will run on, in full. They are examples only: "
            "the search will run on other documents of this kind, so use them to learn how such documents are laid out "
            "and worded, and do not rely on anything specific to one of them, such as a company name, an amount or a "
            "year.\n\n")
    return head + "".join(f"--- Example document {i} ---\n{text}\n--- End of example document {i} ---\n\n"
                          for i, (_, text) in enumerate(docs, 1))


# ---- Jev chunk scores (artefact of chunkjev_t0.5) ----------------------------------------------------------------
# Defined in docetl/retrieval/jev_chunks.py. Here a query has one target, (name, description), asked as T0.
JEV_MODEL, JEV_MAX_BYTES, JEV_MAX_QUESTIONS = jc.MODEL, jc.MAX_REQUEST_BYTES, jc.MAX_QUESTIONS
JEV_OBJECTIVE, JEV_DEFINITION = jc.OBJECTIVE, jc.DEFINITION
wire = jc.wire


def _targets(target):
    return [{"name": target[0], "description": target[1]}]


def chunk_bounds(text, cpt):
    return jc.chunk_bounds(text, jc.chunk_chars(cpt, CHUNK_TOKENS))


def jev_payload(text, bounds, first, last, target):
    """Request scoring chunks first..last. target = (name, description) of what Jev looks for."""
    return jc.payload(text, bounds, first, last, _targets(target), JEV_MODEL)


def jev_plan(text, bounds, target):
    """[(first, last)] scored chunk ranges, one per request."""
    return jc.plan(text, bounds, _targets(target), JEV_MODEL, JEV_MAX_BYTES)


def score_document(text, cpt, target, backend):
    """Jev scores every chunk of one document. backend.decide(payload) -> {"answers": {...}, "usage": {...}}."""
    bounds = chunk_bounds(text, cpt)
    return {"bounds": bounds, **jc.score(text, bounds, _targets(target), backend, JEV_MODEL, JEV_MAX_BYTES)}
