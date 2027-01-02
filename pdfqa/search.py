"""Two ways to find passages: by meaning, and by matching words."""
import math
import re
from collections import Counter

import faiss
import numpy as np

from . import ModelError

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it many much my of "
    "on or that the there this to was what when where which who will with you your".split()
)


def load_embedder(name=EMBEDDING_MODEL):
    # Imported here because it is slow and keyword search does not need it.
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(name)
    except Exception as error:  # Network, disk and format errors have no shared type.
        raise ModelError(f"Could not load {name}") from error


class SemanticIndex:
    """Turn passages into vectors and find the closest ones with FAISS."""

    def __init__(self, passages, embedder):
        self.passages, self.embedder = passages, embedder
        vectors = self._embed([p.text for p in passages])
        # With unit-length vectors, the inner product is cosine similarity.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _embed(self, texts):
        vectors = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")

    def search(self, question, top=3):
        scores, rows = self.index.search(self._embed([question]), min(top, len(self.passages)))
        return [(float(s), self.passages[r]) for s, r in zip(scores[0], rows[0])]


def important_words(text):
    words = (w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS)
    # Drop a plural "s" so that "refunds" matches "refund".
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


class KeywordIndex:
    """BM25: a classic ranking method, used here as the baseline."""

    def __init__(self, passages, k1=1.5, b=0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.counts = [Counter(important_words(p.text)) for p in passages]
        self.lengths = [c.total() for c in self.counts]
        self.average = sum(self.lengths) / len(passages) or 1
        self.containing = Counter(word for c in self.counts for word in c)

    def _score(self, words, i):
        total = 0.0
        for word in words:
            count = self.counts[i][word]
            if count:
                n = self.containing[word]
                rarity = math.log(1 + (len(self.passages) - n + 0.5) / (n + 0.5))
                length = 1 - self.b + self.b * self.lengths[i] / self.average
                total += rarity * count * (self.k1 + 1) / (count + self.k1 * length)
        return total

    def search(self, question, top=3):
        words = set(important_words(question))
        scored = [(self._score(words, i), p) for i, p in enumerate(self.passages)]
        return sorted((s for s in scored if s[0] > 0), key=lambda s: s[0], reverse=True)[:top]


class HybridIndex:
    """Merge several rankings with reciprocal rank fusion.

    BM25 scores and cosine similarities are on different scales, so only the
    positions are used. 60 is the constant from the original RRF paper.
    """

    def __init__(self, indexes, k=60, depth=50):
        self.indexes, self.k, self.depth = indexes, k, depth

    def search(self, question, top=3):
        scores = Counter()
        for index in self.indexes:
            for rank, (_, passage) in enumerate(index.search(question, top=self.depth), start=1):
                scores[passage] += 1 / (self.k + rank)
        return [(score, passage) for passage, score in scores.most_common(top)]
