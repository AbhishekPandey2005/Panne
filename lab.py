"""Interactive Param workshop exercises. All scores come from normalized embeddings."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import streamlit as st

from panne import embed, extract, prepare

LEVELS = [
    "10 · Vector size", "25 · Language leaderboard", "40 · Odd one out",
    "60 · Ask my docs", "100 · Student resource finder",
]
TRANSLATIONS = {
    "English": "I love watching cricket.",
    "Hindi": "मुझे क्रिकेट देखना बहुत पसंद है।",
    "Marathi": "मला क्रिकेट पाहायला खूप आवडते.",
    "Tamil": "எனக்கு கிரிக்கெட் பார்க்க மிகவும் பிடிக்கும்.",
    "Bengali": "আমি ক্রিকেট দেখতে খুব ভালোবাসি।",
    "Telugu": "నాకు క్రికెట్ చూడటం చాలా ఇష్టం.",
}
EXAMPLES = ["मुझे आम पसंद हैं।", "Mangoes are my favourite fruit.",
            "I love eating mangoes.", "The train is late."]

# Original descriptions of public services. The app displays links without crawling them.
RESOURCES = [
    ("National Scholarship Portal", "https://scholarships.gov.in/",
     "Find scholarships, apply for financial support for your studies and track your application."),
    ("DigiLocker", "https://www.digilocker.gov.in/",
     "Get digital copies of marksheets, certificates and other documents from participating issuers."),
    ("ePathshala", "https://epathshala.nic.in/",
     "Read or download NCERT school textbooks and other learning materials."),
    ("NPTEL", "https://nptel.ac.in/",
     "Study engineering and science through online lectures and courses from IITs and IISc."),
    ("National Career Service", "https://www.ncs.gov.in/",
     "Search for jobs, explore careers and find career counselling and job fairs."),
    ("DIKSHA", "https://diksha.gov.in/",
     "Scan QR codes in school textbooks to explore related lessons, videos and classroom activities."),
]


def matrix(texts, key, cache):
    prepare(texts, key, cache)
    return np.stack([cache[t] for t in texts])


def leaderboard(vectors):
    sim = vectors @ vectors.T
    pairs = [(float(sim[i, j]), i, j) for i, j in combinations(range(len(vectors)), 2)]
    return sim, sorted(pairs, reverse=True)


def odd_scores(vectors):
    sim = vectors @ vectors.T
    np.fill_diagonal(sim, 0)
    return sim.sum(axis=1) / (len(vectors) - 1)


def top_three(vectors, query):
    scores = vectors @ query
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:3]]


def document_vectors(texts, key, cache, directory=None, progress=None):
    # Only the ordered passage vectors are written. Never deserialize Python objects.
    fingerprint = sha256(b"param2-embedding/v1")
    for text in texts:
        data = text.encode()
        fingerprint.update(len(data).to_bytes(8, "big"))
        fingerprint.update(data)
    path = directory / (fingerprint.hexdigest() + ".npy") if directory else None
    if path and path.exists():
        try:
            saved = np.load(path, allow_pickle=False)
            if (saved.ndim == 2 and len(saved) == len(texts) and saved.dtype.kind == "f"
                    and np.allclose(np.linalg.norm(saved, axis=1), 1)):
                return saved, True
        except (OSError, ValueError, EOFError):
            pass
    prepare(texts, key, cache, progress)
    vectors = np.stack([cache[t] for t in texts])
    if path:
        directory.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            np.save(temp, vectors, allow_pickle=False)
        Path(temp.name).replace(path)
    return vectors, False


def heatmap(sim):
    # The labels are fixed language names, never user input.
    labels = list(TRANSLATIONS)
    rows = ["<tr><th></th>" + "".join(f"<th>{name}</th>" for name in labels) + "</tr>"]
    low = sim.min()
    for name, row in zip(labels, sim):
        cells = []
        for score in row:
            alpha = (score - low) / max(1 - low, 1e-8)
            ink = "white" if alpha > .65 else "#212047"
            cells.append(f'<td style="background:rgba(76,56,189,{alpha:.3f});color:{ink}">{score:.3f}</td>')
        rows.append(f"<tr><th>{name}</th>{''.join(cells)}</tr>")
    st.html('<div style="overflow:auto"><style>.similarity th,.similarity td{padding:9px;text-align:center}'
            '</style><table class="similarity" style="width:100%">' + "".join(rows) + "</table></div>")


def run_lab(key):
    level = st.selectbox("Challenge", LEVELS)
    index = LEVELS.index(level)
    if not key:
        st.info("Enter your Param API key under Search settings and enable multilingual search.")
    cache = st.session_state.setdefault("lab_cache", {})
    if index == 0:
        st.subheader("Does input length change vector size?")
        word = st.text_input("One word", "Namaste").strip()
        paragraph = st.text_area("One paragraph", "Students in India read documents in many languages. "
                                 "Panne lets them ask a question in one language and find a passage in another.").strip()
    elif index == 1:
        st.subheader("Which translations are closest?")
        for name, text in TRANSLATIONS.items():
            st.write(f"**{name}** · {text}")
    elif index == 2:
        st.subheader("Which sentence doesn’t belong?")
        sentences = [st.text_input(f"Sentence {i}", s).strip() for i, s in enumerate(EXAMPLES, 1)]
    elif index == 3:
        st.subheader("Find the three closest passages")
        pdf = st.file_uploader("Upload a text PDF", type="pdf", key="lab_pdf")
        persist = st.checkbox("Save document vectors on this machine for reuse after restart",
                              help="Stores .npy files under .panne-cache on the server. Use on your own computer.")
        question = st.text_input("Question about the PDF", key="lab_question").strip()
        if not pdf:
            st.session_state.pop("lab_document", None)
            return
    else:
        st.subheader("Find the right student service in India")
        st.write("Describe what you need in your language. Compare three official portals.")
        question = st.text_input("What do you need?", "मुझे पढ़ाई के लिए छात्रवृत्ति कहाँ मिलेगी?").strip()
        with st.expander("Two-minute demo"):
            st.write("Start with the Hindi scholarship question. Open the best match to verify the source. "
                     "Then try the Tamil textbook question below and compare the top three scores.")
            st.code("எனக்கு NCERT பாடப்புத்தகங்கள் எங்கே கிடைக்கும்?", language=None)

    if not st.button("Run challenge", type="primary", disabled=not key):
        return
    started = perf_counter()
    try:
        with st.spinner("Comparing with Param…", show_time=True):
            if index == 0:
                if len(word.split()) != 1 or len(paragraph.split()) < 2:
                    raise ValueError("Enter one word and a paragraph of several words.")
                sizes = [len(embed(t, key, cache)) for t in (word, paragraph)]
                a, b = st.columns(2)
                a.metric("One word · dimensions", sizes[0])
                b.metric("Paragraph · dimensions", sizes[1])
                st.write("Both inputs have the same vector size." if sizes[0] == sizes[1]
                         else "The two vector sizes differ.")
            elif index == 1:
                sim, pairs = leaderboard(matrix(list(TRANSLATIONS.values()), key, cache))
                labels = list(TRANSLATIONS)
                score, i, j = pairs[0]
                st.success(f"Closest pair · {labels[i]} and {labels[j]} · {score:.4f}")
                heatmap(sim)
                st.table([{"Rank": rank, "Pair": f"{labels[i]} ↔ {labels[j]}", "Cosine": f"{s:.4f}"}
                          for rank, (s, i, j) in enumerate(pairs, 1)])
            elif index == 2:
                if not all(sentences):
                    raise ValueError("Fill in all four sentences.")
                scores = odd_scores(matrix(sentences, key, cache))
                winners = np.flatnonzero(np.isclose(scores, scores.min()))
                st.write("**Odd one out**" if len(winners) == 1 else "**Tie for lowest average**")
                for i in winners:
                    st.text(sentences[i])
                st.table([{"Sentence": s, "Mean similarity to the other three": f"{score:.4f}"}
                          for s, score in zip(sentences, scores)])
            else:
                if not question:
                    raise ValueError("Enter a question first.")
                if index == 3:
                    data = pdf.getvalue()
                    identity = sha256(data).digest()
                    if st.session_state.get("lab_document", {}).get("id") != identity:
                        passages, _ = extract(data)
                        st.session_state.lab_document = dict(id=identity, passages=passages, cache={})
                    doc = st.session_state.lab_document
                    passages = doc["passages"]
                    texts = [t for _, t in passages]
                    progress = st.empty()
                    try:
                        vectors, loaded = document_vectors(
                            texts, key, doc["cache"], Path(".panne-cache") if persist else None,
                            lambda done, total: progress.progress(done / total, text=f"{done} of {total} passages"))
                    finally:
                        progress.empty()
                    st.caption(f"{len(texts)} passages · " + ("Loaded saved vectors" if loaded else
                               "Vectors saved" if persist else "Session only"))
                    query = embed(question, key, doc["cache"])
                else:
                    vectors = matrix([name + " " + desc for name, _, desc in RESOURCES], key, cache)
                    query = embed(question, key, cache)
                st.caption("Ranked by cosine similarity. The closest matches may still be unrelated.")
                for rank, (i, score) in enumerate(top_three(vectors, query), 1):
                    with st.container(border=True):
                        if index == 3:
                            page, text = passages[i]
                            st.caption(f"#{rank} · Page {page} · Cosine {score:.4f}")
                            st.text(text)
                        else:
                            name, url, desc = RESOURCES[i]
                            st.write(f"**{rank}. [{name}]({url})**")
                            st.write(desc)
                            st.caption(f"Cosine {score:.4f}")
        st.caption(f"Time · {perf_counter() - started:.2f} s")
    except (ValueError, OSError) as exc:
        st.error(str(exc))
