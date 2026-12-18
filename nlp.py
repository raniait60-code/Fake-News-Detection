# nlp.py - text pipeline (tokenization -> stop words -> stemming) for English and Arabic + similarity
import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from nltk.stem.isri import ISRIStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

AR_CHARS = re.compile(r"[\u0600-\u06FF]")
en_stem = lru_cache(maxsize=None)(PorterStemmer().stem)
ar_stem = lru_cache(maxsize=None)(ISRIStemmer().stem)
THRESHOLD = {"semantic": 0.6, "tfidf": 0.35}  # minimum similarity to count as "found in source"


def normalize_ar(text):
    """Remove diacritics/tatweel and unify letter variants (أ إ آ -> ا, ى -> ي, ة -> ه)."""
    return re.sub(r"[\u064B-\u0652\u0640]", "", text).translate(str.maketrans("إأآىة", "ااايه"))


AR_STOP = {normalize_ar(w) for w in """في من على الى عن مع هذا هذه هذان ذلك تلك هو هي هم هن انه انها انهم كان كانت كانوا
يكون تكون ان او ثم قد لا ما لم لن كل بعد قبل بين حتى عند هناك التي الذي الذين اللذين اللي ايضا كما لكن اذا
بعض غير خلال حول ضد منذ اي يا وقد وان وهو وهي ولا ولم بان فيه فيها به بها له لها لهم منه منها عنه عنها
اما اذ اذن اين كيف لماذا متى هل نحن انا انت انتم""".split()}


def analyze(text):
    """Run the pipeline and return every step (used by the model, the source check and the UI)."""
    arabic = bool(AR_CHARS.search(text))
    if arabic:
        tokens = re.findall(r"[\u0621-\u064A]+", normalize_ar(text))
        kept = [w for w in tokens if w not in AR_STOP]
        stems = [ar_stem(w) for w in kept]
    else:
        tokens = re.findall(r"[a-z']+", text.lower())
        kept = [w for w in tokens if w not in ENGLISH_STOP_WORDS]
        stems = [en_stem(w) for w in kept]
    return {"lang": "ar" if arabic else "en", "tokens": tokens, "filtered": kept, "stems": stems}


def preprocess(text):
    """English-only tokenizer used by the trained model (kept as is so the cached model stays valid)."""
    return [en_stem(w) for w in re.findall(r"[a-z']+", text.lower()) if w not in ENGLISH_STOP_WORDS]


_embedder = None  # None = still loading / not started, False = not installed, else the model


def _load_embedder():
    global _embedder
    try:
        from sentence_transformers import SentenceTransformer
        
        _embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    except Exception:
        _embedder = False


def start_embedder():
    """Load the optional multilingual embeddings in the background (pip install sentence-transformers).
    Until it is ready, requests use TF-IDF, so the first check never waits for the download."""
    import threading
    threading.Thread(target=_load_embedder, daemon=True).start()


def similarities(text, titles):
    """Compare text with each title. Returns (scores, method) - semantic if embeddings exist, else TF-IDF."""
    embedder = _embedder
    if embedder:
        vectors = embedder.encode([text] + titles)
        return cosine_similarity(vectors[:1], vectors[1:])[0], "semantic"
    vec = TfidfVectorizer(tokenizer=lambda s: analyze(s)["stems"], lowercase=False, token_pattern=None)
    matrix = vec.fit_transform([text] + titles)
    return cosine_similarity(matrix[:1], matrix[1:])[0], "tfidf"
