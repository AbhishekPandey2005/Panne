# Panne

Panne highlights a supporting sentence or table row and shows its source page alongside.
Select **Enlarge** to inspect the page. On narrow screens the preview appears below the answer.
For long excerpts, expand **Full passage** for context. **Other matches** shows up to two alternatives.
The preview is rendered locally using PDFium through pypdfium2 and Pillow.
Scanned pages without text are skipped. The original language is preserved.
Panne uses PDF text positions to recover spacing between columns and within words.
If that would change the sequence of characters, it keeps the plain extraction.
Complex layouts and unusual fonts can still cause spacing or reading order errors.

## Run locally

Use Python 3.12 in the extracted project folder.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`.
Upload a PDF, enter a question and select **Find answer**.

Panne uses font size and numbered headings to locate sections. It filters likely contents
entries and page numbers before indexing. Citations always count from the first PDF page.
For broad English questions about a paper's main problem or a competition's winning rules,
Panne can limit search to a matching problem statement or judging section and use the heading
as the query. These heuristics can miss unusual layouts or select an unintended heading.

Offline search matches keywords and prefers exact phrases. For multilingual
search enter your team key under **Search settings** or set `PARAM_API_KEY` in a local
`.env` file. Keep that file private.

## Model calls

With multilingual search enabled, the first search sends the question and
each distinct passage in the search scope (up to 600 characters each) separately to
`POST https://api-3cf4b59f.bharatgen.com/v1/embeddings` using
`param2-embedding`, following BharatGen's Param Embeddings Lab.
To highlight text inside the winning passage, Panne reuses the query vector and
embeds up to eight sentences or groups of adjacent sentences through the same API.
A single sentence needs no extra calls. An exact heading match highlights the first
statement under it. Further searches send only uncached text for the current document and session.
Enlarging the page makes no model calls.
Large PDFs can take many requests. Cosine similarity ranks passages locally.
The 0.4 cutoff is provisional. A match may mention the topic without answering.
Offline mode makes no model calls. No text generation or OCR.

## Evaluation

Streamlit upload and offline search on the four-page Embeddathon 2026 brief
produced 22 passages. After tuning on these examples, all four top results
contained the answer (winning rules p. 4, first prize p. 4, submissions close p. 3, eligibility
p. 2). A weather forecast query returned no match. This small development
check does not measure general accuracy.

Run `python -m unittest` for PDF extraction, preview, highlighting, keyword and simulated embedding checks.
`test_columns.pdf` is a synthetic résumé with fictional contact details.
`test_paper.pdf` is a synthetic report made with ReportLab. For “What is the main problem
solved in this paper?” the offline app highlighted section 3.2's first sentence on PDF
page 8 (printed page 5), skipping both contents pages and the chapter divider.
Live multilingual highlighting still needs verification. With a key, try “पहला पुरस्कार कितना है?”
and check for ₹1,00,000 on page 4.
