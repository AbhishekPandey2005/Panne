import os
from base64 import b64encode
from hashlib import sha256
from html import escape
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from panne import answer_span, extract, search, search_query
from preview import render_page


def illustration(filename):
    svg = Path(__file__).with_name(filename).read_bytes()
    return "data:image/svg+xml;base64," + b64encode(svg).decode("ascii")


def marked_passage(text, span):
    start, end = span
    if start == end:
        return escape(text)
    return (escape(text[:start]) + "<mark>" + escape(text[start:end])
            + "</mark>" + escape(text[end:]))


@st.dialog("Source page", width="large")
def enlarge(image, number):
    st.caption(f"Page {number}")
    st.image(image, width="stretch")


load_dotenv()
st.set_page_config(page_title="Panne · Ask your PDF", page_icon="📖", layout="wide")
st.html("""
<style>
.stApp {background:#f8f8fc;color:#202344}
.block-container {max-width:862px;padding:3.6rem 1.35rem}
.block-container:has(.st-key-document) {max-width:1100px}
header[data-testid="stHeader"] {background:transparent}
.brand {display:flex;gap:10px;align-items:center;font: bold 32px Georgia;letter-spacing:-1.4px}
.hero {position:relative;overflow:hidden;border-radius:23px;background:#e6e7ff;
 padding:42px 36% 42px 36px;margin:9px 0 12px}
.hero strong {display:block;font:normal clamp(36px,5vw,54px)/1.06 Georgia;
 letter-spacing:-1.8px;color:#202344}
.hero em {color:#5143c6}
.hero p {margin:16px 0 0;color:#535679;line-height:1.55;max-width:370px}
.hero img {position:absolute;right:1%;top:4%;height:92%;width:35%}
[data-testid="stFileUploaderDropzone"] {background:white;border:1.5px dashed #aaa9d7;
 border-radius:16px;padding:24px}
[data-testid="stForm"] {background:white;border:1px solid #dfdff0;border-radius:18px;padding:22px}
[data-testid="stTextInput"] input {padding:12px}
.answer {background:white;border-radius:18px;border:1px solid #dedff1;padding:25px;
 box-shadow:0 6px 22px #24245306;overflow-wrap:anywhere}
.answer header {display:flex;align-items:center;justify-content:space-between;
 color:#5545bf;font-weight:600;font-size:14px}
.answer span {background:#eeedff;border-radius:20px;padding:5px 13px}
.answer blockquote {white-space:pre-wrap;border-left:3px solid #9387ef;
 margin:21px 0 3px;padding:0 0 0 18px;font:19px/1.65 Georgia,serif;color:#262847}
.answer mark {background:#ffebac;color:#272039;border-radius:3px;padding:2px 0;
 box-decoration-break:clone;-webkit-box-decoration-break:clone}
.st-key-source {background:white;border:1px solid #dedff1;border-radius:18px;padding:16px}
.st-key-source img {border:1px solid #e6e6f1;border-radius:6px}
.source-title {color:#5545bf;font-weight:600;font-size:14px}
@media(max-width:620px){.hero{padding:26px 22px}.hero img{display:none}
.answer{padding:18px}.brand{font-size:26px}}
</style>
""")

with st.container(horizontal=True, vertical_alignment="center"):
    st.html(f"""<div class="brand"><img src="{illustration('book.svg')}" alt="">Panne</div>""")
    with st.popover("Search settings", icon=":material/tune:"):
        key = os.getenv("PARAM_API_KEY", "").strip()
        if not key:
            key = st.text_input("Param API key", type="password",
                                help="Add a key to search across languages.").strip()
        semantic = st.toggle("Multilingual search", value=bool(key), disabled=not key)
        st.caption("Multilingual search sends your question and PDF passages to BharatGen Param. Offline search stays on this computer.")
        if not semantic:
            key = ""

state = st.session_state
if "doc" not in state:
    st.html(f"""
    <div class="hero"><strong>Ask your PDF.<br><em>Find the page.</em></strong>
    <p>Ask a question and see the highlighted answer alongside the original page.</p>
    <img src="{illustration('document.svg')}" alt=""></div>""")

pdf = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
mode = "Multilingual · Param" if key else "Offline · Keyword search"
if not pdf:
    if state.pop("doc", None):
        st.rerun()
    st.caption(f"{mode}   •   Choose a PDF with selectable text.")
    st.stop()
data = pdf.getvalue()
identity = sha256(data).hexdigest()
if state.get("doc", {}).get("id") != identity:
    state.pop("doc", None)
    try:
        passages, skipped = extract(data)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except Exception:
        st.error("Could not read this PDF. Try another copy.")
        st.stop()
    state.doc = dict(id=identity, passages=passages, skipped=skipped, cache={})
    st.rerun()

doc = state.doc
with st.container(key="document"):
    st.caption(f"{mode}   •   {len(doc['passages'])} passages" +
               (f"   •   {doc['skipped']} pages without text skipped" if doc["skipped"] else ""))
with st.form("search"):
    question = st.text_input("Ask your PDF", placeholder="What would you like to know?",
                             key=f"question-{identity}").strip()
    submit = st.form_submit_button("Find answer", type="primary", icon=":material/search:")
if submit:
    doc.pop("result", None)
    if not question:
        st.warning("Enter a question first.")
    else:
        try:
            with st.spinner("Finding the closest passage…"):
                hits = search(doc["passages"], question, key, doc["cache"])
                span = (0, 0)
                if hits:
                    query = search_query(doc["passages"], question)
                    try:
                        span = answer_span(hits[0][1], query, key, doc["cache"])
                    except ValueError:
                        # A failed sentence request should not hide a good passage.
                        st.warning("Sentence highlighting is unavailable. Showing the original passage.")
                doc["result"] = (mode, question, hits, span)
        except ValueError as e:
            st.error(str(e))

if doc.get("result", ())[:2] == (mode, question):
    hits, span = doc["result"][2:]
    if not hits:
        st.info("No relevant passage found. Try different words from the document.")
        st.stop()
    page, passage = hits[0]
    start, end = span
    compact = len(passage) > 320 and 0 < end - start < len(passage) - 50
    quote = marked_passage(passage, span)
    focus = f"<mark>{escape(passage[start:end])}</mark>" if compact else quote
    answer, source = st.columns([1.12, 1], gap="medium")
    with answer:
        st.html(f"""<article class="answer"><header>Best match<span>Page {page}</span></header>
        <blockquote dir="auto">{focus}</blockquote></article>""")
        if compact:
            with st.expander("Full passage"):
                st.html(f'<div dir="auto" style="white-space:pre-wrap;overflow-wrap:anywhere">{quote}</div>')
        if len(hits) > 1:
            with st.expander("Other matches"):
                for other_page, other_text in hits[1:]:
                    st.caption(f"Page {other_page}")
                    st.text(other_text)
    with source, st.container(key="source"):
        try:
            if doc.get("preview", (None,))[0] != page:
                doc["preview"] = (page, render_page(data, page))
            image = doc["preview"][1]
        except ValueError:
            st.info(f"Preview unavailable. Open page {page} in your PDF.")
        else:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.html(f'<div class="source-title">Source · Page {page}</div>')
                if st.button("Enlarge", icon=":material/open_in_full:"):
                    enlarge(image, page)
            st.image(image, width="stretch")
