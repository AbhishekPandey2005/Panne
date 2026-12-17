import os
from hashlib import sha256
from html import escape

import streamlit as st
from dotenv import load_dotenv

from panne import extract, search

load_dotenv()
st.set_page_config(page_title="Panne · Ask your PDF", page_icon="📖")
st.html("""
<style>
.stApp {background:#f8f8fc;color:#202344}
.block-container {max-width:862px;padding:3.6rem 1.35rem}
header[data-testid="stHeader"] {background:transparent}
.brand {display:flex;gap:10px;align-items:center;font: bold 32px Georgia;letter-spacing:-1.4px}
.hero {position:relative;overflow:hidden;border-radius:23px;background:#e6e7ff;
 padding:42px 36% 42px 36px;margin:9px 0 12px}
.hero strong {display:block;font:normal clamp(36px,5vw,54px)/1.06 Georgia;
 letter-spacing:-1.8px;color:#202344}
.hero em {color:#5143c6}
.hero p {margin:16px 0 0;color:#535679;line-height:1.55;max-width:370px}
.hero svg {position:absolute;right:1%;top:4%;height:92%;width:35%}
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
@media(max-width:620px){.hero{padding:26px 22px}.hero svg{display:none}
.answer{padding:18px}.brand{font-size:26px}}
</style>
""")

with st.container(horizontal=True, vertical_alignment="center"):
    st.html("""<div class="brand"><svg width="37" height="37" viewBox="0 0 40 40" aria-hidden="true">
    <rect width="40" height="40" rx="11" fill="#5646ce"/>
    <path fill="#fff" d="M7 10q7 0 12 4v18q-5-4-12-4z"/>
    <path fill="#c5c3ff" d="M33 10q-7 0-12 4v18q5-4 12-4z"/></svg>Panne</div>""")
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
    st.html("""
    <div class="hero"><strong>Ask your PDF.<br><em>Find the page.</em></strong>
    <p>Upload a document and ask a question. Read the original words with the page number alongside.</p>
    <svg viewBox="0 0 260 230" aria-hidden="true">
    <circle cx="130" cy="115" r="99" fill="#d5d5ff"/>
    <g stroke="#302977" stroke-width="2.5" stroke-linejoin="round">
    <rect x="51" y="36" width="132" height="164" rx="9" fill="#8c82eb" transform="rotate(-12 117 118)"/>
    <g transform="rotate(8 138 110)">
    <rect x="71" y="23" width="132" height="170" rx="9" fill="#fffefa"/>
    <path d="M157 23v45l13-9 13 9V23Z" fill="#ffad77"/>
    <path d="M91 56h46M91 79h90M91 94h74M91 140h92M91 155h53" stroke="#9996c7" stroke-width="5" stroke-linecap="round"/>
    <path d="M89 116h86" stroke="#ffd18c" stroke-width="13"/>
    <path d="M91 116h80" stroke-width="4"/></g>
    <path d="M190 153l39 43" stroke-width="18" stroke-linecap="round"/>
    <circle cx="165" cy="128" r="43" fill="#fff" fill-opacity=".3" stroke-width="8"/>
    <path d="M138 121q3-12 15-17" fill="none" stroke="white" stroke-width="6" stroke-linecap="round"/>
    <path d="M36 25q0 17-14 17 14 0 14 17 0-17 14-17-14 0-14-17Z" fill="#ffad77"/>
    </g></svg></div>""")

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
                doc["result"] = (mode, question, search(doc["passages"], question, key, doc["cache"]))
        except ValueError as e:
            st.error(str(e))

if doc.get("result", ())[:2] == (mode, question):
    hits = doc["result"][2]
    if not hits:
        st.info("No relevant passage found. Try different words from the document.")
        st.stop()
    page, passage = hits[0]
    st.html(f"""<article class="answer"><header>Best match<span>Page {page}</span></header>
    <blockquote dir="auto">{escape(passage)}</blockquote></article>""")
    if len(hits) > 1:
        with st.expander("Other matches"):
            for page, passage in hits[1:]:
                st.caption(f"Page {page}")
                st.text(passage)
