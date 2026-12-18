# app.py - Fake News Detection (Flask + scikit-learn + source check on Roya / Sarayanews)
import csv, os, re, sqlite3, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

import joblib
from flask import Flask, jsonify, request, send_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from nlp import THRESHOLD, analyze, preprocess, similarities, start_embedder  # preprocess must stay importable for model.joblib

DATA_URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
DATA_FILE, MODEL_FILE, DB_FILE = "fake_or_real_news.csv", "model.joblib", "history.db"
SOURCES = {"Roya News": "royanews.tv", "Sarayanews": "sarayanews.com"}  # trusted sites

app = Flask(__name__)
db = sqlite3.connect(DB_FILE, check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS checks(label TEXT, confidence REAL, source TEXT, time REAL)")


# ---------- NLP model (English dataset) ----------
def train_model():
    if os.path.exists(MODEL_FILE):
        return joblib.load(MODEL_FILE)
    if not os.path.exists(DATA_FILE):
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    with open(DATA_FILE, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["text"]]
    texts = [(r["title"] + ". " + r["text"])[:3000] for r in rows]
    labels = [int(r["label"] == "FAKE") for r in rows]
    vec = TfidfVectorizer(tokenizer=preprocess, lowercase=False, token_pattern=None, max_features=50000)
    model = make_pipeline(vec, LogisticRegression(C=10, max_iter=1000)).fit(texts, labels)
    joblib.dump(model, MODEL_FILE)
    return model


model = train_model()


# ---------- Source check (Roya / Sarayanews) ----------
def find_in_sources(text, arabic):
    """Search the trusted sites for the claim. Returns (score, method, source dict or None)."""
    words = " ".join(re.findall(r"\w+", text)[:12])
    sites = " OR ".join(f"site:{d}" for d in SOURCES.values())
    lang = {"hl": "ar", "gl": "JO", "ceid": "JO:ar"} if arabic else {"hl": "en"}
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": f"{words} ({sites})", **lang})
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as r:
            items = ET.fromstring(r.read()).findall(".//item")[:15]
        titles, sites_ = zip(*[(i.findtext("title", "").rpartition(" - ")[0] or i.findtext("title", ""),
                                i.findtext("title", "").rpartition(" - ")[2]) for i in items])
        scores, method = similarities(text, list(titles))
    except Exception:
        return 0, None, None
    best = max(range(len(items)), key=lambda i: scores[i])
    return float(scores[best]), method, {"name": sites_[best], "link": items[best].findtext("link")}


def classify(text, steps):
    """Return (label, confidence %, source or None, similarity method)."""
    arabic = steps["lang"] == "ar"
    score, method, source = find_in_sources(text, arabic)
    if method and score >= THRESHOLD[method]:
        return "real", round(min(60 + score * 40, 99), 1), source, method
    if arabic:  # the trained model is English-only: unverified Arabic news is flagged
        return "fake", 70.0, None, method
    p = model.predict_proba([text])[0][1]
    return ("fake" if p >= 0.5 else "real"), round(max(p, 1 - p) * 100, 1), None, method


# ---------- API ----------
@app.errorhandler(Exception)
def on_error(e):
    app.logger.exception(e)  # full traceback shows in the server window
    return jsonify(error=str(e)), 500


@app.get("/")
def home():
    return send_file("index.html")


@app.post("/api/check")
def check_news():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()[:1000]
    if not text:
        return jsonify(error="empty text"), 400
    steps = analyze(text)
    label, confidence, source, method = classify(text, steps)
    db.execute("INSERT INTO checks VALUES(?,?,?,?)", (label, confidence, source and source["name"], time.time()))
    db.commit()
    steps = {k: (v[:15] if isinstance(v, list) else v) for k, v in steps.items()}
    return jsonify(label=label, confidence=confidence, source=source, method=method, steps=steps)


@app.get("/api/state")
def state():
    rows = db.execute("SELECT label, confidence, source, time FROM checks ORDER BY time DESC").fetchall()
    keys = ("label", "confidence", "source", "time")
    return jsonify(history=[dict(zip(keys, r)) for r in rows[:50]],
                   fake=sum(r[0] == "fake" for r in rows), total=len(rows))


if __name__ == "__main__":
    if not app.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":  # once, not in the reloader's parent
        start_embedder()
    app.run(debug=True)
