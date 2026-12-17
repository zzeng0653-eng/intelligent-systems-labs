"""BM25 по методичке ЛР3 (п. 2.1): своя реализация, k1 = 1,2, b = 0,75, IDF Lucene.

Токенизация: нижний регистр и последовательности латинских букв и цифр, без стемминга
и стоп-слов. Сумма идёт по различным словам запроса, оценки — в float64.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, documents: dict[str, str], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids: list[str] = sorted(documents, key=lambda d: int(d))
        self.tf: dict[str, Counter] = {}
        lengths: list[int] = []
        df: Counter = Counter()
        for doc_id in self.doc_ids:
            tokens = tokenize(documents[doc_id])
            counts = Counter(tokens)
            self.tf[doc_id] = counts
            lengths.append(len(tokens))
            df.update(counts.keys())
        self.N = len(self.doc_ids)
        self.avgdl = (sum(lengths) / self.N) if self.N else 0.0
        self.lengths = dict(zip(self.doc_ids, lengths))
        self.idf = {term: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5))
                    for term, n in df.items()}
        self.vocab = set(self.idf)

    # ------------------------------------------------------------------
    def score(self, query: str, doc_id: str) -> float:
        terms = set(tokenize(query))
        counts = self.tf[doc_id]
        dl = self.lengths[doc_id]
        total = 0.0
        for term in terms:
            f = counts.get(term, 0)
            if not f:
                continue
            idf = self.idf.get(term, 0.0)
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            total += idf * f * (self.k1 + 1.0) / denom
        return float(total)

    def search(self, query: str, top: int = 20) -> list[tuple[str, float]]:
        scored = [(doc_id, self.score(query, doc_id)) for doc_id in self.doc_ids]
        positive = [(d, s) for d, s in scored if s > 0.0]
        positive.sort(key=lambda pair: (-pair[1], int(pair[0])))
        return positive[:top]


def documents_from_corpus(corpus: dict[str, dict]) -> dict[str, str]:
    """Текст документа для BM25: заголовок и аннотация целиком."""
    return {doc_id: (doc["title"] + " " + " ".join(doc["abstract"])).strip()
            for doc_id, doc in corpus.items()}
