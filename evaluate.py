"""Reproduce the offline evaluation with python evaluate.py. No model calls."""
from pathlib import Path
from panne import extract, search, answer_span, search_query

CASES = [
    ("paper", "What is the problem statement here?", 8, "miss connecting services"),
    ("paper", "How many villages are in the district?", 7, "eight villages"),
    ("paper", "What was the median wait reduced by?", 10, "five minutes"),
    ("paper", "How many simulated trips did each trial use?", 9, "ten thousand"),
    ("paper", "How long can a passenger wait during a transfer?", 8, "thirty minutes"),
    ("paper", "What is the weather forecast?", None, ""),
    ("columns", "What is the email?", 1, "demo@example.test"),
    ("columns", "What is the GPA?", 1, "7.81"),
    ("columns", "What is the salary?", None, ""),
]

# Controlled, same-language text checks, independent of PDF extraction.
LANGUAGES = [
    ("Hindi", "परीक्षा कब है?", "परीक्षा सोमवार को है।"),
    ("Sanskrit", "परीक्षा कदा?", "परीक्षा सोमवासरे भवति।"),
    ("Marathi", "परीक्षा कधी आहे?", "परीक्षा सोमवारी आहे."),
    ("Tamil", "தேர்வு எப்போது?", "தேர்வு திங்கட்கிழமை நடைபெறும்."),
    ("Telugu", "పరీక్ష ఎప్పుడు?", "పరీక్ష సోమవారం జరుగుతుంది."),
    ("Bengali", "পরীক্ষা কবে?", "পরীক্ষা সোমবার হবে।"),
    ("Gujarati", "પરીક્ષા ક્યારે છે?", "પરીક્ષા સોમવારે છે."),
    ("Kannada", "ಪರೀಕ್ಷೆ ಯಾವಾಗ?", "ಪರೀಕ್ಷೆ ಸೋಮವಾರ ನಡೆಯಲಿದೆ."),
    ("Malayalam", "പരീക്ഷ എപ്പോൾ?", "പരീക്ഷ തിങ്കളാഴ്ച നടക്കും."),
    ("Punjabi", "ਪ੍ਰੀਖਿਆ ਕਦੋਂ ਹੈ?", "ਪ੍ਰੀਖਿਆ ਸੋਮਵਾਰ ਨੂੰ ਹੈ।"),
]


def baseline(passages, question):
    # Exact whitespace-delimited word overlap, no stemming or stop-word filter.
    def tokens(text):
        return {w.strip(".,?!:;") for w in text.lower().split()}
    scores = [len(tokens(question) & tokens(text)) for _, text in passages]
    return passages[scores.index(max(scores))] if max(scores) else None


def correct(hit, page, expected):
    if page is None:
        return hit is None
    return bool(hit and hit[0] == page and expected in hit[1])


if __name__ == "__main__":
    docs = {name: extract(Path(__file__).with_name(f"test_{name}.pdf").read_bytes())[0]
            for name in ("paper", "columns")}
    total = simple = 0
    for name, q, page, expected in CASES:
        passages = docs[name]
        hits = search(passages, q)
        hit = hits[0] if hits else None
        other = baseline(passages, q)
        total += correct(hit, page, expected)
        simple += correct(other, page, expected)
        result = "No match"
        if hit:
            start, end = answer_span(hit[1], search_query(passages, q))
            result = f"p. {hit[0]} " + hit[1][start:end]
        print(q, result, correct(hit, page, expected), "baseline", other and other[0], correct(other, page, expected))
    print("PDF cases", len(CASES), "Panne", total, "baseline", simple)
    for language, query, fact in LANGUAGES:
        hits = search([(1, "The library opens at noon."), (2, fact)], query)
        print(language, query, hits)
