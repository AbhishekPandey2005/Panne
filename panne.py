import io
import unicodedata

import numpy as np
import requests
from pypdf import PdfReader

URL = "https://api-3cf4b59f.bharatgen.com/v1/embeddings"


def extract(data):
    pdf = PdfReader(io.BytesIO(data))
    if pdf.is_encrypted:
        raise ValueError("Unlock the PDF before uploading it.")
    passages = []
    skipped = 0
    for page, obj in enumerate(pdf.pages, 1):
        text = " ".join((obj.extract_text() or "").split())
        if not text:
            skipped += 1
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


STOP = set("a an the is are do does i to of in on what how where when who for can will be my and about".split())


def words(text):
    s = unicodedata.normalize("NFC", text.casefold())
    tokens = "".join(c if c.isalnum() or unicodedata.category(c).startswith("M")
                       else " " for c in s).split()
    return [w for w in tokens if w not in STOP]


def search(passages, question, key="", cache=None):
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
            scores.append(coverage + 0.2 * exact + min(density, 8) * 0.005)
        cutoff = 0.5
    return [passages[i] for i in np.argsort(-np.array(scores), kind="stable")
            if scores[i] >= cutoff][:3]
