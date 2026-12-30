"""Text preprocessing. The raw text is never changed; these functions make a separate representation."""

import re
import string
import unicodedata
from functools import partial

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from classyra.prep.catalog import by_id

URL = re.compile(r"https?://\S+|www\.\S+")
NUMBER = re.compile(r"\d+")
PUNCTUATION = str.maketrans({c: " " for c in string.punctuation + "“”‘’«»…—–"})


def normalize(text: str, *, unicode=False, lowercase=False, strip_urls=False, strip_numbers=False,
              strip_punctuation=False) -> str:
    if unicode:
        text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    if strip_urls:
        text = URL.sub(" ", text)
    if strip_numbers:
        text = NUMBER.sub(" ", text)
    if strip_punctuation:
        text = text.translate(PUNCTUATION)
    return " ".join(text.split())


def build(steps: list[dict]):
    """An unfitted vectorizer whose preprocessing is picklable, so it can be saved with a model."""
    s = by_id(steps)
    token, v = s["tokenize"]["params"], s["vectorize"]["params"]
    options = dict(
        preprocessor=partial(normalize, **s["normalize"]["params"]),
        lowercase=False,
        min_df=v["min_df"],
        max_df=float(v["max_df"]),
        max_features=v["max_features"],
        binary=v["method"] == "binary",
    )
    if token["method"] == "char":
        options |= {"analyzer": "char_wb", "ngram_range": (3, 5)}
    else:
        options |= {"analyzer": "word", "ngram_range": (1, v["ngram_max"]),
                    "token_pattern": r"(?u)\b\w+\b" if token["method"] == "word" else r"\S+",
                    "stop_words": "english" if token["stop_words"] else None}
    if v["method"] == "tfidf":
        return TfidfVectorizer(sublinear_tf=v["sublinear"], **options)
    return CountVectorizer(dtype=np.float64, **options)  # LightGBM rejects integer matrices


def tokens(vectorizer, text: str) -> list[str]:
    return vectorizer.build_analyzer()(text)
