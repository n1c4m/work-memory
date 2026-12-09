"""
BM25 sparse encoder (dependency-free).

Produces Qdrant sparse vectors for hybrid search. Documents get the BM25
term-frequency component; the IDF component is computed server-side by
Qdrant (collection sparse vector configured with `modifier=IDF`). Queries
get a weight of 1.0 per unique term.

Tokenization is language-agnostic (no stemming) so it works for mixed
French/English content; accents are folded so "décision" matches
"decision". The point of the sparse leg is exact matching on proper nouns,
acronyms and product names (project code names, tools, vendors...), which dense
embeddings tend to miss.
"""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter

K1 = 1.2
B = 0.75
AVG_DOC_LEN = 256.0  # tokens; same default as fastembed's Bm25

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS = frozenset(
    """
    a an and are as at be but by for from has have he her his i if in into is it its
    me my no not of on or our she so than that the their them then there these they
    this to was we were what when where which who why will with you your
    au aux avec ce ces cet cette dans de des du elle elles en est et etre eu il ils
    je la le les leur leurs lui ma mais me mes moi mon ne nos notre nous on ou par
    pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous
    y c d j l m n s t ca fait faire tres bien alors donc voila ouais oui non
    """.split()
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(_fold(text or ""))
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS and len(t) <= 40]


def _index(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def encode_document(text: str) -> tuple[list[int], list[float]]:
    """Return (indices, values) for a document."""
    tokens = tokenize(text)
    if not tokens:
        return [], []
    doc_len = len(tokens)
    norm = K1 * (1 - B + B * doc_len / AVG_DOC_LEN)
    weights: dict[int, float] = {}
    for token, tf in Counter(tokens).items():
        idx = _index(token)
        weights[idx] = weights.get(idx, 0.0) + tf * (K1 + 1) / (tf + norm)
    indices = sorted(weights)
    return indices, [weights[i] for i in indices]


def encode_query(text: str) -> tuple[list[int], list[float]]:
    """Return (indices, values) for a query."""
    indices = sorted({_index(t) for t in tokenize(text)})
    return indices, [1.0] * len(indices)
