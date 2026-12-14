"""Headings and sections of plain extracted text, for the Section view (menu.py: section_n0). No model calls.

Design and measurements: section_view/DESIGN.md. Every constant is fixed for all corpora; the only per-query input is
the heading regex, proposed once per query by an LLM that sees the query only (runner.propose, HEADING_PROMPT).

Extent of a section:
  paged    the workload gives page starts (FinanceBench 10-Ks): from the heading line to the end of its page.
           Not "to the next heading of the same rank": in plain 10-K text a statement's own sub-lines ("Cash Flows from
           Operating Activities", "Years Ended") look like headings of the same rank, so that rule kept the capex row
           in 44 of 100 filings, against 99 for the page end (2026-12-05). Known limit: a section running over several
           pages without repeating its title (10-K Item 7) is cut at the end of its first page.
  Not headings (2026-12-06, measured on the 100 filings: capex row still kept in 99, kept text 0.79% -> 0.78% with the
  frozen regex, median non-TOC headings per filing 780 -> 644): value-like lines ("None.", "Other 1,551", "Signatures 113")
  and runs of RUN_LINES or more headings on consecutive lines (TOCs, indexes, table columns; 3 would drop real
  statement titles: 93/100). TOC entries in paged text come from whole TOC pages only; the single-line rule is unpaged only.
  unpaged  no page starts (CUAD contracts): to the next non-TOC heading of the same or a higher rank (rank 0 =
           ARTICLE / PART / ITEM / roman numeral; rank d = a d-level number such as 8 (1) or 8.2 (2); un-numbered short
           lines = 1; run-in titles = 2).
"""
import bisect
import re

from menu import merge

# ---- fixed constants (all corpora) ------------------------------------------------------------------------
MAX_HEAD_CHARS = 100        # a heading line is at most this long (stripped)
MAX_HEAD_WORDS = 14
MAX_TITLE_WORDS = 10        # run-in title: at most this many leading words before ". " or ":"
RUN_LINES = 5               # this many headings on consecutive lines are a list (TOC, index, table column), not headings
TOC_PAGE_LINES = 5          # a page (or 2,000-char window) with this many "title ... page-number" lines is a TOC
TOC_RUN = 6                 # unpaged only: this many consecutive headings, each followed by < TOC_GAP chars of body, are a TOC
                            # (v1 used 4 and applied it to paged text too; that flagged real 10-K statement titles)
TOC_GAP = 120
SMALL = {"of", "and", "the", "to", "for", "in", "on", "a", "an", "or", "by", "with", "&", "-", "at", "from", "its"}

KEYWORD = r"(?:ARTICLE|Article|SECTION|Section|ITEM|Item|PART|Part|CLAUSE|Clause|Schedule|SCHEDULE|Exhibit|EXHIBIT)"
PREFIX = re.compile(rf"^(?:(?P<kw>{KEYWORD})\s+)?\(?(?P<num>\d{{1,2}}(?:\.\d{{1,2}})*|[IVX]{{1,5}}|[A-H]|[a-h]|[ivx]{{1,4}})(?P<punct>[.):])?(?=\s|$)")
INLINE = re.compile(r"(?<=[.;:\])\"”])\s{1,6}(?=(?:(?:Section|SECTION|ARTICLE|Article)\s+[\dIVX]+|\d{1,2}(?:\.\d{1,2})*\.?|[A-Z]\.|\([a-z]{1,3}\))\s+[A-Z])")
NUMTOK = re.compile(r"\(?\$?\d[\d,]*(?:\.\d+)?\)?%?")
TOC_LINE = re.compile(r"^[^\d].*[A-Za-z].*?(?:\.{3,}|\s)\s*(?:\d{1,3}|[ivx]{1,4})\s*$")
VALUE_WORDS = {"none", "nil", "na", "not", "applicable", "yes", "no"}
AMOUNT = re.compile(r"\$\s*\d|\d{1,3}(?:,\d{3})+|\d\s*%")
LABELLED_NUMBER = re.compile(r"(?i)\b(?:note|item|part|section|article|exhibit|schedule|form|fiscal|year)\s*$")
RUNIN = re.compile(r"^((?:[A-Z][\w'’/&-]*|of|and|the|to|for|in|on|a|an|or|by|with|&|-)(?:\s+(?:[A-Z][\w'’/&-]*|of|and|the|to|for|in|on|a|an|or|by|with|&|-)){0,%d})\s*[.:]\s+\S" % (MAX_TITLE_WORDS - 1))


def _lines(text):
    """(start, end, line) for every line; long lines are also split before inline dotted clause numbers."""
    out, pos = [], 0
    for raw in text.split("\n"):
        s, e = pos, pos + len(raw)
        pos = e + 1
        cuts = [s] + [s + m.end() for m in INLINE.finditer(raw)] + [e]
        for a, b in zip(cuts, cuts[1:]):
            out.append((a, b, text[a:b]))
    return out


def _caps_or_title(s):
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    if sum(c.isupper() for c in letters) / len(letters) >= 0.8:
        return True
    words = [w for w in re.findall(r"[A-Za-z][\w'’-]*", s) if w.lower() not in SMALL]
    return bool(words) and sum(w[0].isupper() for w in words) / len(words) >= 0.7


def _title_from(rest, line_is_short):
    """Title of a numbered heading: text before the first '. ' or ':' (if early), else the whole short line."""
    if line_is_short:
        return rest
    m = RUNIN.match(rest)
    if m:
        return m.group(1)
    words = rest.split()
    run = []
    for w in words[:MAX_TITLE_WORDS]:
        if w[:1].isupper() or w.lower() in SMALL:
            run.append(w)
        else:
            break
    return " ".join(run)


def _value_like(t):
    """A value, an answer word or a page reference rather than a title: "None.", "Other 1,551", "Signatures 113"."""
    if not [w for w in re.findall(r"[A-Za-z]{2,}", t) if w.lower() not in VALUE_WORDS]:
        return True
    if AMOUNT.search(t):
        return True
    m = re.search(r"\s(\d+)\.?$", t)           # a trailing number, unless a year or a label's number ("Note 12")
    return bool(m) and not re.fullmatch(r"(?:19|20)\d\d", m.group(1)) and not LABELLED_NUMBER.search(t[:m.start()])


def headings(text, page_starts=None):
    """List of headings: {start, end (line end), title, rank, toc, kind}.

    Not headings: value-like lines (_value_like), and every heading in a run of RUN_LINES or more on consecutive lines.
    """
    lines = _lines(text)
    H = []
    for i, (a, b, raw) in enumerate(lines):
        s = raw.strip()
        if not s or not (s[0].isalnum() or s[0] == "("):
            continue
        short = len(s) <= MAX_HEAD_CHARS and len(s.split()) <= MAX_HEAD_WORDS
        m = PREFIX.match(s)
        h = None
        if m and (m.group("kw") or m.group("punct") or "." in m.group("num") or (m.group("num").isdigit() and short)):
            num, kw = m.group("num"), m.group("kw")
            if num.isalpha() and not kw and not m.group("punct"):   # bare letters / roman need "." or ")"
                num = None
            if num is not None:
                rest = s[m.end():].strip().lstrip(".-–—: ")
                if not rest and kw is None and not m.group("punct"):
                    rest = None
                if rest == "" and i + 1 < len(lines):                       # "ARTICLE 8" / "GOVERNING LAW" on the next line
                    nxt = lines[i + 1][2].strip()
                    rest = nxt if 0 < len(nxt) <= MAX_HEAD_CHARS else ""
                if rest and (rest[0].isupper() or kw):
                    title = _title_from(rest, short)
                    if title and len(NUMTOK.findall(title)) <= 1 and not _value_like(title):
                        if (kw or "").upper() in ("ARTICLE", "PART", "ITEM") or re.fullmatch(r"[IVX]+", num):
                            rank = 0
                        elif num.isalpha():                                   # (a), A., (iv)
                            rank = 3
                        else:
                            rank = num.count(".") + 1
                        h = {"title": s[:m.end()] + " " + title, "rank": rank, "kind": "numbered"}
        if (h is None and short and s[0].isupper() and s[-1] not in ",;" and len(NUMTOK.findall(s)) <= 1
                and _caps_or_title(s) and not _value_like(s)):
            h = {"title": s, "rank": 1, "kind": "line"}
        if h is None and not short:
            r = RUNIN.match(s)
            if r and len(r.group(1).split()) <= MAX_TITLE_WORDS and _caps_or_title(r.group(1)) and not _value_like(r.group(1)):
                h = {"title": r.group(1), "rank": 2, "kind": "runin"}
        if h:
            # one "title ... page-number" line is a TOC entry only in unpaged text; paged text uses whole TOC pages
            # (_mark_toc), since a 10-K repeats "Section title  63" in every page footer (2026-12-06)
            h.update(start=a, end=b, line=i, whole_line=short,
                     toc=not page_starts and bool(TOC_LINE.match(s)) and len(NUMTOK.findall(s)) == 1)
            H.append(h)
    H = _drop_runs(H)
    _mark_toc(text, H, lines, page_starts)
    return H


def _drop_runs(H):
    """Drop every heading in a run of RUN_LINES or more headings on consecutive lines."""
    out, run = [], []
    for h in H + [None]:
        if run and (h is None or h["line"] != run[-1]["line"] + 1):
            if len(run) < RUN_LINES:
                out += run
            run = []
        if h is not None:
            run.append(h)
    return out


def _mark_toc(text, H, lines, page_starts):
    # (1) pages / 2,000-char windows dense with "title ... page number" lines
    toc_pos = [a for a, b, raw in lines if raw.strip() and TOC_LINE.match(raw.strip()) and len(NUMTOK.findall(raw)) == 1
               and len(raw.strip()) <= MAX_HEAD_CHARS + 10 and _caps_or_title(NUMTOK.sub("", raw))]
    if page_starts:
        per = {}
        for p in toc_pos:
            k = bisect.bisect_right(page_starts, p) - 1
            per[k] = per.get(k, 0) + 1
        bad = {k for k, n in per.items() if n >= TOC_PAGE_LINES}
        for h in H:
            if bisect.bisect_right(page_starts, h["start"]) - 1 in bad:
                h["toc"] = True
    else:
        for h in H:
            lo, hi = bisect.bisect_left(toc_pos, h["start"] - 1000), bisect.bisect_right(toc_pos, h["start"] + 1000)
            if hi - lo >= TOC_PAGE_LINES:
                h["toc"] = True
    # (2) unpaged only: runs of headings with almost no body between them (outlines without page numbers)
    if page_starts:
        return
    run = []
    for j, h in enumerate(H + [None]):
        # only whole-line headings can be TOC entries: a run-in heading has its body on the same line
        gap_ok = h is not None and h["whole_line"] and j + 1 < len(H) and H[j + 1]["start"] - h["end"] < TOC_GAP
        if h is not None and h["whole_line"]:
            run.append(h)
        if not gap_ok:
            if len(run) >= TOC_RUN:
                for x in run:
                    x["toc"] = True
            run = []


def sections(text, H, page_starts=None, neighbours=0):
    """[start, end) of the section each heading opens."""
    n = len(text)
    body = [h for h in H if not h["toc"]]
    out = []
    if page_starts:
        ends = page_starts[1:] + [n]
        for h in body:
            k = bisect.bisect_right(page_starts, h["start"]) - 1
            out.append((h, h["start"], ends[min(len(ends) - 1, k + neighbours)]))
        return out
    for j, h in enumerate(body):
        end, seen = n, 0
        for g in body[j + 1:]:
            if g["rank"] <= h["rank"]:
                if seen == neighbours:
                    end = g["start"]
                    break
                seen += 1
        out.append((h, h["start"], end))
    return out



def section_view(text, rx, page_starts=None, neighbours=0, cap_share=None, first_only=False, H=None):
    """Kept intervals: every non-TOC section whose heading title matches rx. [] when no heading matches.

    cap_share: each matched section is cut to at most this share of the document (None = whole section).
    """
    H = headings(text, page_starts) if H is None else H
    secs = [(h, a, b) for h, a, b in sections(text, H, page_starts, neighbours) if rx.search(h["title"])]
    if first_only:
        secs = secs[:1]
    iv = []
    for h, a, b in secs:
        if cap_share is not None:
            b = min(b, a + int(cap_share * len(text)))
        iv.append((a, b))
    return merge(iv), len(secs)



def outline(text, H):
    """The text an LLM would read to pick sections itself: one non-TOC heading title per line."""
    return "\n".join(h["title"] for h in H if not h["toc"])
