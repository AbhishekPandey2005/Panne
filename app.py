import os
from hashlib import sha256

import streamlit as st
from dotenv import load_dotenv

from panne import extract, search

load_dotenv()
st.set_page_config(page_title="Panne · PDF search", page_icon="📖")
st.html("""<style>
.stApp {background:#faf8f2;color:#203d35}
h1,h2,h3 {font-family:Georgia,serif!important;letter-spacing:-.03em}
h1 {font-size:4rem!important}
.block-container {max-width:790px;padding-top:4rem}
[data-testid="stVerticalBlockBorderWrapper"] {background:white}
</style>""")
st.title("Panne")
st.write("Ask a question and find the original passage, with its page number.")
key = os.getenv("PARAM_API_KEY", "").strip()
if not key:
    with st.expander("Enable multilingual search"):
        key = st.text_input("Param API key", type="password").strip()
semantic = st.toggle("Multilingual search", value=bool(key), disabled=not key)
if semantic:
    st.caption("Searching sends your question and PDF passages to BharatGen Param.")
else:
    st.caption("Offline keyword search · Use words from the PDF.")
    key = ""

pdf = st.file_uploader("Choose a PDF with selectable text", type=["pdf"])
state = st.session_state
if not pdf:
    state.pop("doc", None)
    st.stop()
data = pdf.getvalue()
identity = sha256(data).digest()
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
doc = state.doc
st.caption(f"{len(doc['passages'])} passages · {doc['skipped']} pages skipped without text")
with st.form("search"):
    question = st.text_input("Your question", placeholder="What is the submission deadline?")
    submit = st.form_submit_button("Find passages", type="primary")
if submit and not question.strip():
    st.warning("Enter a question first.")
elif submit:
    try:
        with st.spinner("Searching your PDF…"):
            hits = search(doc["passages"], question.strip(), key, doc["cache"])
    except ValueError as e:
        st.error(str(e))
        st.stop()
    if not hits:
        st.info("No relevant passage found. Try rephrasing your question.")
    for i, (page, passage) in enumerate(hits):
        with st.container(border=True):
            st.caption(f"{'Best match' if not i else 'Related passage'} · Page {page}")
            st.text(passage)
