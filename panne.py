import io
import re
import unicodedata
from collections import Counter

import numpy as np
import requests
from pypdf import PdfReader

URL = "https://api-3cf4b59f.bharatgen.com/v1/embeddings"


def page_text(page, plain):
    """Recover spacing from glyph positions without dropping or reordering text."""
    try:
        layout = page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False)
    except Exception:
        # Unsupported fonts and malformed streams can fail only in layout mode.
        return plain
    if not layout or "".join(layout.split()) != "".join(plain.split()):
        return plain
    return layout


def format_section(lines, headings):
    rows = []
    in_paragraph = False
    for line in lines:
        if not line.strip():
            continue
        # Preserve distinct fields in tables, but let ordinary paragraphs reflow.
        cells = re.split(r"\s{3,}", line.strip())
        row = "    ".join(" ".join(cell.split()) for cell in cells)
        is_prose = len(cells) == 1 and line.strip() not in headings
        # A label or a row ending in a number/time often marks a list or table.
        new_item = re.match(r"^(?:[•▪‣]|[^:]{1,40}:\s)", row)
        end_of_row = rows and re.search(
            r"\d(?:\s*[ap]\.?m\.?|\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*)?$",
            rows[-1], re.I)
        if in_paragraph and is_prose and not new_item and not end_of_row:
            rows[-1] += " " + row
        else:
            rows.append(row)
        in_paragraph = is_prose
    return "\n".join(rows)


def extract(data):
    pdf = PdfReader(io.BytesIO(data))
    if pdf.is_encrypted:
        raise ValueError("Unlock the PDF before uploading it.")
    passages = []
    skipped = 0
    for page, obj in enumerate(pdf.pages, 1):
        spans = []

        def record(t, cm, tm, font, size):
            if t.strip():
                spans.append((t.strip(), size))

        raw = obj.extract_text(visitor_text=record) or ""
        if not raw.strip():
            skipped += 1
            continue
        sizes = Counter()
        for fragment, size in spans:
            sizes[size] += len(fragment)
        body = max(sizes, key=sizes.get, default=0)
        headings = {t for t, size in spans if size > body * 1.15 and len(t) < 100}
        sections = []
        for line in page_text(obj, raw).splitlines():
            if line.strip() in headings or not sections:
                sections.append([])
            sections[-1].append(line)
        for section in sections:
            text = format_section(section, headings)
            start = 0
            while start < len(text):
                end = start + 600
                if end >= len(text):
                    passages.append((page, text[start:]))
                    break
                boundary = max(text.rfind(mark, start + 300, end) for mark in (". ", "। ", "? "))
                if boundary >= 0:
                    end = boundary + 1
                else:
                    end = max(start + 500, text.rfind(" ", start + 500, end))
                passages.append((page, text[start:end]))
                start = text.find(" ", end - 100, end) + 1 or end - 100
    if not passages:
        raise ValueError("No readable text. Choose a PDF with selectable text.")
    return passages, skipped


def embed(text, key, cache):
    if text not in cache:
        try:
            response = requests.post(URL, headers={"Authorization": f"Bearer {key}"},
                                     json={"model": "param2-embedding", "input": text},
                                     timeout=60, allow_redirects=False)
        except requests.RequestException:
            raise ValueError("Could not reach Param. Check your connection and retry.") from None
        if response.status_code != 200:
            raise ValueError(f"Param returned HTTP {response.status_code}. Check your key or retry later.")
        try:
            v = np.asarray(response.json()["data"][0]["embedding"], dtype=float)
            norm = np.linalg.norm(v)
            if v.ndim != 1 or not np.isfinite(norm) or norm == 0:
                raise ValueError
            cache[text] = v / norm
        except (KeyError, ValueError, TypeError, IndexError):
            raise ValueError("Param returned an invalid embedding.") from None
    return cache[text]


STOP = set("a an the is it are do does i to of in on what how where when who for can will be my and about".split())


def words(text):
    s = unicodedata.normalize("NFC", text.casefold())
    tokens = "".join(c if c.isalnum() or unicodedata.category(c).startswith("M")
                       else " " for c in s).split()
    return [w[:-1] if w.isascii() and w.endswith("s") and len(w) > 4 and not w.endswith(("ss", "us", "is")) else w
            for w in tokens if w not in STOP]


def search_query(passages, question):
    # Resolve common contest terminology against headings present in this PDF.
    terms = set(words(question))
    if terms & {"win", "winning", "winner"} and terms & {"rule", "criteria", "decided", "chosen"}:
        for _, passage in passages:
            title, sep, _ = passage.partition("\n")
            if sep and set(words(title)) & {"judging", "judged", "scoring", "evaluation"}:
                return title
    return question


def search(passages, question, key="", cache=None):
    question = search_query(passages, question)
    if key:
        cache = {} if cache is None else cache
        q = embed(question, key, cache)
        scores = [float(embed(t, key, cache) @ q) for _, t in passages]
        cutoff = 0.4
    else:
        terms = words(question)
        if not terms:
            return []
        scores = []
        for _, text in passages:
            tokens = words(text)
            coverage = len(set(terms).intersection(tokens)) / len(set(terms))
            phrase = " " + " ".join(terms) + " "
            exact = phrase in " " + " ".join(tokens) + " "
            density = sum(tokens.count(t) for t in set(terms))
            title, sep, _ = text.partition("\n")
            title_match = bool(sep and set(terms) & set(words(title)))
            scores.append(coverage + 0.2 * exact + 0.1 * title_match / max(1, len(words(title))) + min(density, 8) * 0.005)
        cutoff = 0.5
    return [passages[i] for i in np.argsort(-np.array(scores), kind="stable")
            if scores[i] >= cutoff][:3]


# Keep source offsets so highlighting never rewrites the quoted text.
_BREAK = re.compile(r"\n+|(?<=[.!?।॥؟۔])\s+|(?<=[。！？])\s*")


def sentence_spans(text):
    first, sep, rest = text.partition("\n")
    heading = (sep and rest and len(first) <= 90 and "  " not in first
               and not re.search(r"[:.!?।॥؟۔。！？\d]", first))
    start = len(first) + 1 if heading else 0
    spans = []
    for boundary in _BREAK.finditer(text, start):
        if boundary.start() > start:
            spans.append((start, boundary.start()))
        start = boundary.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def answer_span(text, question, key="", cache=None):
    """Find the supporting sentence within the already selected passage."""
    spans = sentence_spans(text)
    if len(spans) <= 1:
        return spans[0] if spans else (0, 0)
    terms = words(question)
    if terms and spans[0][0] and terms == words(text[:spans[0][0]]):
        return spans[0]
    if key:
        # Group only when needed, with no more than eight new Param requests.
        if len(spans) > 8:
            cuts = [i * len(spans) // 8 for i in range(9)]
            spans = [(spans[i][0], spans[j - 1][1]) for i, j in zip(cuts, cuts[1:])]
        cache = {} if cache is None else cache
        q = embed(question, key, cache)
        scores = [float(embed(text[a:b], key, cache) @ q) for a, b in spans]
        return spans[int(np.argmax(scores))]

    def match(span):
        tokens = words(text[span[0]:span[1]])
        exact = bool(terms) and f" {' '.join(terms)} " in f" {' '.join(tokens)} "
        return exact, len(set(terms).intersection(tokens))

    return max(spans, key=match)
