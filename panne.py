import io
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from pypdf import PdfReader

URL = "https://api-3cf4b59f.bharatgen.com/v1/embeddings"

# Contents pages often continue without repeating the "Contents" heading.
_LEADER = re.compile(r"(?:(?:[.·․]\s*){4,}|(?:…\s*){2,})(?:\d+|[ivxlcdm]+)?$", re.I)
_CONTENTS = re.compile(r"(?:table of contents|contents|list of (?:figures|tables))", re.I)
_NUMBERED = re.compile(r"^(?:\d+\.)+\d+\.?\s+[^\W\d_]")
_PAGE_NUMBER = re.compile(r"(?:page\s+)?(?:\d+|[ivx]+)(?:\s+(?:of|/)\s+\d+)?", re.I)


def content_lines(text):
    """Remove navigation rows before they can be joined to prose or split across chunks."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    # Keep numbers inside a page, e.g. values in a table.
    if _PAGE_NUMBER.fullmatch(lines[-1]) and (len(lines) == 1 or not lines[-2].endswith(":")):
        lines.pop()
    if lines and _PAGE_NUMBER.fullmatch(lines[0]):
        lines.pop(0)
    leaders = sum(bool(_LEADER.search(line)) for line in lines)
    index = any(_CONTENTS.fullmatch(line) for line in lines[:2])
    # Also detect undotted, numbered contents on continuation pages.
    entries = [bool(re.match(r"^\d+(?:\.\d+)*\.?\s+\D.+\s+\d+$", line))
               for line in lines]
    dense = sum(entries) >= max(4, .75 * len(lines))
    index = index or leaders >= 2 or (dense and any(_NUMBERED.match(line) for line in lines))
    kept = []
    for line, entry in zip(lines, entries):
        if _LEADER.search(line) or _CONTENTS.fullmatch(line):
            continue
        if index and (entry or re.search(r"\s{3,}(?:\d+|[ivxlcdm]+)$", line, re.I)):
            continue
        kept.append(line)
    return kept


def numbered_heading(line):
    return (len(line) < 100 and bool(_NUMBERED.match(line))
            and not line.endswith((".", "?", "!", "।")))


_SECTION_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+)")
_PROBLEM = re.compile(
    r"(?:research |main |the )?problem(?: statement| definition| formulation| description)?"
    r"|statement of the problem|research challenge", re.I)


def section_name(line):
    return " ".join(_SECTION_PREFIX.sub("", line).split()).rstrip(":")


def looks_like_title(line):
    name = section_name(line.strip())
    return (bool(name) and len(name.split()) <= 7 and name[0].isupper()
            and not re.search(r"[\d.!?।॥؟。:;@=]|\s{3,}", _SECTION_PREFIX.sub("", line.strip()))
            and not line.rstrip().endswith(":"))


def has_content(text):
    """Reject bare headings and page numbers, retaining short facts and labelled values."""
    text = text.strip()
    if not text or _PAGE_NUMBER.fullmatch(text):
        return False
    if "\n" in text:
        return True
    if numbered_heading(text) or _PROBLEM.fullmatch(section_name(text)):
        return False
    return not looks_like_title(text)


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
        lines = content_lines(page_text(obj, raw))
        headings.update(line for line in lines if numbered_heading(line)
                        or _PROBLEM.fullmatch(section_name(line)))
        # A heading may use the same font as the body or a smaller font than a chapter title.
        for i, line in enumerate(lines[:-1]):
            if (looks_like_title(line) and len(line.split()) <= 5
                    and len(lines[i + 1].split()) >= 8 and lines[i + 1][0].isupper()):
                headings.add(line)
        if not lines:
            continue
        if len(lines) <= 2 and re.fullmatch(r"chapter\s+[\divxlcdm]+", lines[0], re.I):
            continue
        if len(lines) == 1 and re.fullmatch(
                r"(?:[\d.]+\s+)?(?:abstract|introduction|problem statement|results?(?: and analysis)?"
                r"|conclusions?|references|bibliography)", lines[0], re.I):
            continue
        sections = []
        for line in lines:
            if line in headings or not sections:
                sections.append([])
            sections[-1].append(line)
        for section in sections:
            if len(section) == 1 and section[0] in headings:
                continue
            text = format_section(section, headings)
            if not has_content(text):
                continue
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
        raise ValueError("No searchable passages found. Choose a PDF with selectable body text.")
    return passages, skipped


def request_vectors(texts, key):
    batch = len(texts) > 1
    try:
        response = requests.post(URL, headers={"Authorization": f"Bearer {key}"},
                                 json={"model": "param2-embedding", "input": texts if batch else texts[0]},
                                 timeout=60, allow_redirects=False)
    except requests.RequestException:
        raise ValueError("Could not reach Param. Check your connection and retry.") from None
    if batch and response.status_code in (400, 413, 422):
        return None
    if response.status_code != 200:
        raise ValueError(f"Param returned HTTP {response.status_code}. Check your key or retry later.")
    try:
        rows = response.json()["data"]
        if len(rows) != len(texts):
            raise ValueError
        # Use the API's indices, since responses may arrive out of order.
        if batch:
            rows = sorted(rows, key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(texts))):
                raise ValueError
        vectors = np.asarray([row["embedding"] for row in rows], dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) if vectors.ndim == 2 else None
        if norms is None or not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError
        return vectors / norms
    except (KeyError, ValueError, TypeError, IndexError):
        if batch:
            return None
        raise ValueError("Param returned an invalid embedding.") from None


def embed(text, key, cache):
    if text not in cache:
        cache[text] = request_vectors([text], key)[0]
    return cache[text]


def prepare(texts, key, cache, progress=None):
    missing = list(dict.fromkeys(t for t in texts if t not in cache))
    total = len(missing)
    if not total:
        return
    if progress:
        progress(0, total)
    done = 0
    while total >= 4 and done < total and cache.get(None, True):
        batch = missing[done:done + 12]
        vectors = request_vectors(batch, key)
        if vectors is None:
            cache[None] = False  # Only probe batch support once per document.
            break
        cache.update(zip(batch, vectors))
        done += len(batch)
        if progress:
            progress(done, total)
    # Bound both concurrent and queued work if the API only accepts single inputs.
    if done < total:
        with ThreadPoolExecutor(max_workers=3) as pool:
            while done < total:
                jobs = {pool.submit(request_vectors, [t], key): t for t in missing[done:done + 3]}
                for job in as_completed(jobs):
                    cache[jobs[job]] = job.result()[0]
                    done += 1
                    if progress:
                        progress(done, total)


STOP = set("a an the is it are do does i to of in on what how where when who for can will be my and about here this that please".split())


def words(text):
    s = unicodedata.normalize("NFC", text.casefold())
    tokens = "".join(c if c.isalnum() or unicodedata.category(c).startswith("M")
                       else " " for c in s).split()
    return [w[:-1] if w.isascii() and w.endswith("s") and len(w) > 4 and not w.endswith(("ss", "us", "is")) else w
            for w in tokens if w not in STOP]


def search_query(passages, question):
    terms = set(words(question))
    # Route broad research questions to a section that actually has body text.
    # Keep specific questions (e.g. "problem with battery life") intact.
    if terms & {"problem", "challenge", "issue"} and terms <= {
        "problem", "challenge", "issue", "main", "central", "primary", "research", "core",
        "paper", "study", "report", "work", "thesis", "document", "article", "project",
        "this", "that", "by", "solve", "solved", "address", "addressed", "being", "statement", "based",
    }:
        for _, passage in passages:
            title, _, body = passage.partition("\n")
            if body.strip() and _PROBLEM.fullmatch(section_name(title)):
                return title
    if terms & {"win", "winning", "winner"} and terms & {"rule", "criteria", "decided", "chosen"}:
        for _, passage in passages:
            title, sep, _ = passage.partition("\n")
            if sep and set(words(title)) & {"judging", "judged", "scoring", "evaluation"}:
                return title
    return question


def keyword_score(text, terms):
    if not terms:
        return 0.0
    tokens = words(text)
    unique = set(terms)
    coverage = len(unique.intersection(tokens)) / len(unique)
    exact = f" {' '.join(terms)} " in f" {' '.join(tokens)} "
    title, sep, _ = text.partition("\n")
    heading = words(title) if sep else []
    title_match = len(unique.intersection(heading)) / max(1, len(heading))
    density = sum(t in unique for t in tokens)
    return coverage + 0.2 * exact + 0.1 * title_match + min(density, 8) * 0.005


def search(passages, question, key="", cache=None, progress=None):
    passages = [(page, text) for page, text in passages if has_content(text)]
    query = search_query(passages, question)
    if query != question:
        passages = [(page, text) for page, text in passages if text.startswith(query + "\n")]
    if not passages:
        return []
    terms = words(query)
    if key:
        cache = {} if cache is None else cache
        q = embed(query, key, cache)
        prepare([t for _, t in passages], key, cache, progress)

    ranked = []
    for page, text in passages:
        lexical = keyword_score(text, terms)
        if key:
            # A lexical bonus can break close ties without requiring shared vocabulary.
            similarity = float(cache[text] @ q)
            score = similarity + 0.18 * min(lexical, 1.3)
            if similarity < 0.30 or score < 0.46:
                continue
        else:
            score = lexical
            if score < 0.50:
                continue
        ranked.append((score, page, text))
    ranked.sort(key=lambda hit: -hit[0])
    hits = []
    seen = set()
    for score, page, text in ranked:
        if key and score < ranked[0][0] - 0.18:
            break
        normalized = " ".join(text.casefold().split())
        if normalized not in seen:
            hits.append((page, text))
            seen.add(normalized)
        if len(hits) == 3:
            break
    return hits


# Keep source offsets so highlighting never rewrites the quoted text.
_BREAK = re.compile(r"\n+|(?<=[.!?।॥؟۔])\s+|(?<=[。！？])\s*")


def sentence_spans(text):
    first, sep, rest = text.partition("\n")
    heading = (sep and rest and (numbered_heading(first) or
               (len(first) <= 90 and "  " not in first and not re.search(r"[:.!?।॥؟۔。！？\d]", first))))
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
        prepare([text[a:b] for a, b in spans], key, cache)
        scores = [float(cache[text[a:b]] @ q) for a, b in spans]
        return spans[int(np.argmax(scores))]

    def match(span):
        tokens = words(text[span[0]:span[1]])
        exact = bool(terms) and f" {' '.join(terms)} " in f" {' '.join(tokens)} "
        return exact, len(set(terms).intersection(tokens))

    return max(spans, key=match)
