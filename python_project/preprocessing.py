import html

import re

import unicodedata

from functools import lru_cache

import nltk

from nltk.corpus import stopwords

from nltk.stem import PorterStemmer

from nltk.stem import WordNetLemmatizer

def _ensure(package, *paths):
    for path in paths:
        try:
            nltk.data.find(path)
            return
        except LookupError:
            pass
    nltk.download(package, quiet=True)

_ensure("stopwords", "corpora/stopwords", "corpora/stopwords.zip")

_ensure("wordnet", "corpora/wordnet", "corpora/wordnet.zip")

URL_RE      = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+|bit\.ly/\S+)", re.I)

EMAIL_RE    = re.compile(r"\S+@\S+\.\S+")

HTML_RE     = re.compile(r"<[^>]+>")

HANDLE_RE   = re.compile(r"@\w+")

HASHTAG_RE  = re.compile(r"#(\w+)")

SPACE_RE    = re.compile(r"\s+")

DATELINE_RE = re.compile(r"^\s*(?:[A-Za-z.,'\-/ ]{1,80})?\(Reuters\)\s*[-\u2013\u2014:]*\s*")

BOILERPLATE = [
    re.compile(p, re.I) for p in [
        r"featured image(?: via)?[^\n]{0,100}",
        r"image via[^\n]{0,100}",
        r"photo by[^\n]{0,100}",
        r"getty images?",
        r"21st century wire says",
        r"read more:[^\n]{0,150}",
        r"our standards:? the thomson reuters trust principles\.?",
        r"(?:additional )?(?:reporting|writing|editing) by [^.\n]{0,150}\.?",
        r"\(?reuters\)?",
    ]
]

QUOTE_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})

def clean_light(s):
    """Remove links and source names while keeping case and punctuation."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", html.unescape(s)).translate(QUOTE_MAP)
    s = HTML_RE.sub(" ", s)
    s = DATELINE_RE.sub("", s, count=1)
    s = URL_RE.sub(" ", s)
    s = EMAIL_RE.sub(" ", s)
    s = HANDLE_RE.sub(" ", s)
    s = HASHTAG_RE.sub(r"\1", s)
    for pattern in BOILERPLATE:
        s = pattern.sub(" ", s)
    return SPACE_RE.sub(" ", s).strip()

STOP = set(stopwords.words("english")) - {"no", "nor", "not"}

lemmatizer = WordNetLemmatizer()

ABBREVIATIONS = [
    (re.compile(r"\bU\.S\.A\.?|\bU\.S\.?", re.I), "usa"),
    (re.compile(r"\bU\.K\.?", re.I), "uk"),
    (re.compile(r"\bU\.N\.?", re.I), "un"),
]

CONTRACTIONS = [
    (re.compile(r"won't", re.I), "will not"),
    (re.compile(r"can't", re.I), "cannot"),
    (re.compile(r"n't", re.I), " not"),
    (re.compile(r"'re", re.I), " are"),
    (re.compile(r"'ve", re.I), " have"),
    (re.compile(r"'ll", re.I), " will"),
    (re.compile(r"'d", re.I), " would"),
    (re.compile(r"'m", re.I), " am"),
    (re.compile(r"'s\b", re.I), ""),
]

NON_ALPHA_RE = re.compile(r"[^a-z\s]")

@lru_cache(maxsize=None)
def lemma(word: str) -> str:
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, pos="n"), pos="v")

def preprocess_heavy(s):
    """Expand abbreviations, remove stopwords and lemmatize."""
    for pattern, replacement in ABBREVIATIONS:
        s = pattern.sub(replacement, s)
    s = s.lower()
    for pattern, replacement in CONTRACTIONS:
        s = pattern.sub(replacement, s)
    words = NON_ALPHA_RE.sub(" ", s).split()
    return " ".join(lemma(w) for w in words if len(w) > 1 and w not in STOP)

stemmer = PorterStemmer()

@lru_cache(maxsize=50000)
def stem(word):
    return stemmer.stem(word)

def search_text(text):
    """Prepare stems for the search index."""
    words = re.findall("[a-z]+", text.lower())
    return " ".join(stem(w) for w in words if w not in STOP)
