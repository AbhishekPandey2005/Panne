# Panne

Panne helps students, researchers and citizens find answers in text PDFs, including when their question and the document are in different languages. It quotes the document in its original language.

Panne highlights a supporting sentence or table row and cites its PDF page number.
The timer shows elapsed search time, including passage preparation and highlighting.
Upload and PDF extraction happen before the timer starts.
For long excerpts, expand **Full passage** for context. **Other matches** shows up to two alternatives.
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
For multilingual mode, copy [.env.example](.env.example) to `.env` and set `PARAM_API_KEY` locally, or enter the key in Search settings. Offline mode needs no key.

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
each distinct passage in the search scope (up to 600 characters each) to
`POST https://api-3cf4b59f.bharatgen.com/v1/embeddings` using
`param2-embedding`, following BharatGen's Param Embeddings Lab.
To highlight text inside the winning passage, Panne reuses the query vector and
embeds up to eight sentences or groups of adjacent sentences through the same API.
A single sentence needs no extra calls. An exact heading match highlights the first
statement under it. Further searches send only uncached text for the current document and session.
For four or more new texts, Panne tries batches of up to 12. If Param rejects lists
or returns unusable batch data, Panne switches to at most three concurrent single
requests. The progress bar counts uncached passages. Retry after a rate limit
to reuse completed work in the same session.
Large PDFs can take many requests. Panne filters likely standalone headings and
page numbers, then combines Param cosine similarity with a local keyword bonus
for term coverage, phrases and headings. Strong cross-language matches need no
shared words. The provisional cutoffs are 0.30 for cosine and 0.46 for the
combined score. Duplicate text and alternatives more than 0.18 behind the best
score are omitted. These heuristics can miss short unpunctuated answers or
return passages that only mention the topic.
Offline mode makes no model calls. No text generation or OCR.

## Evaluation

Run `python evaluate.py` to reproduce these results without credentials.
On nine English queries over the two included synthetic PDFs, **offline Panne
passed 9/9** and **simple keyword matching passed 7/9**. A hit must have
the right PDF page and contain the expected fact in the first passage.
For absent facts the correct result is no match. The baseline selects the first
passage with the most shared distinct lowercase words after splitting on spaces
and trimming edge punctuation. It abstains on zero overlap.

| PDF | Query | Panne returned (excerpt) | Baseline |
| --- | --- | --- | --- |
| Paper | What is the problem statement here? | p. 8, passengers miss connecting services | Correct |
| Paper | How many villages are in the district? | p. 7, eight villages | Correct |
| Paper | What was the median wait reduced by? | p. 10, five minutes | Correct |
| Paper | How many simulated trips did each trial use? | p. 9, ten thousand | Correct |
| Paper | How long can a passenger wait during a transfer? | p. 8, thirty minutes | Correct |
| Paper | What is the weather forecast? | No match | Incorrect, p. 7 |
| Résumé | What is the email? | p. 1, demo@example.test | Incorrect, no match |
| Résumé | What is the GPA? | p. 1, 7.81 | Correct |
| Résumé | What is the salary? | No match | Correct |

These are small development checks. They do not measure live Param accuracy
or demonstrate a general advantage over other search systems.

### Languages tested

English was tested on PDFs. [The evaluation script](evaluate.py) also checked
Hindi, Sanskrit, Marathi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam and
Punjabi in offline text search. All ten queries about the exam date selected
the matching Monday statement over an unrelated English sentence. These checks
exercise same-language keyword matching only. They do not test PDF extraction
in those scripts or cross-language retrieval.

### Additional checks

Streamlit upload and offline search on the four-page Embeddathon 2026 brief
produced 23 passages. After tuning on these examples, all four top results
contained the answer (winning rules p. 4, first prize p. 4, submissions close p. 3, eligibility
p. 2). A weather forecast query returned no match. This small development
check does not measure general accuracy.

Run `python -m unittest` for PDF extraction, highlighting, keyword and simulated embedding checks.
`test_columns.pdf` is a synthetic résumé with fictional contact details.
`test_paper.pdf` is a synthetic report made with ReportLab. For “What is the main problem
solved in this paper?” the offline app highlighted section 3.2's first sentence on PDF
page 8 (printed page 5), skipping both contents pages and the chapter divider.
Live multilingual highlighting still needs verification. With a key, try “पहला पुरस्कार कितना है?”
and check for ₹1,00,000 on page 4.

## Challenge Lab

Open Search settings, enter the team Param key and enable multilingual search.
Choose Challenge Lab, select a level and click Run challenge. All scores come from
the same Param endpoint described above. The lab sends input texts for the chosen
exercise only, using the same batching and session cache. It uses no other model.

| Points | Exercise and Param inputs | What to show |
| --- | --- | --- |
| 10 | One word and one paragraph | Compare the two measured vector lengths. |
| 25 | Six translations about cricket | Heatmap and all 15 unique pairs ranked by cosine similarity. |
| 40 | Four editable sentences | Minimum average similarity to the other three, with ties shown. |
| 60 | PDF passages and a question | Upload the Embeddathon brief and ask “पहला पुरस्कार कितना है?” Show the three highest cosine scores and pages. |
| 100 | Six original descriptions of Indian student services and a question | Demonstrate cross-language portal matching with official links. |

The 60-point exercise returns up to three passages by raw similarity, without
the main app's relevance threshold. To reuse document vectors after a restart,
enable saving on your own computer. Reopen the same PDF with saving enabled.
The app reads NumPy arrays from the ignored .panne-cache folder. Delete this
folder to remove saved vectors. Questions and keys are not written there.

### Two-minute demo

- 0–20 seconds. A student needs funding and knows how to describe it in Hindi.
- 20–60 seconds. Run the default Hindi query and check whether the National
  Scholarship Portal appears first. Show the English descriptions and links.
- 60–100 seconds. Paste the Tamil textbook question from the demo panel.
  Check the rank of ePathshala and compare it with DIKSHA.
- 100–120 seconds. Explain that Param compares each question with six curated
  resources. Students verify the result on the official site.

The leaderboard and service matches must be measured with a live team key.
The included tests use controlled vectors to check ranking and restart behavior.

## Credits

BharatGen provided Param 2 Embedding, the Param Embeddings Lab workshop exercises
and the Embeddathon brief. The app uses Streamlit, pypdf, NumPy, Requests and
python-dotenv. Codex assisted with implementation and testing. The student
finder links to the National Scholarship Portal, DigiLocker, ePathshala,
NPTEL, National Career Service and DIKSHA. Its descriptions are written for
this project and the links are listed in [lab.py](lab.py).
