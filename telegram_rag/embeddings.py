"""Provider boundary with a deterministic, dependency-free demo implementation."""

from collections import Counter
from hashlib import blake2b
from math import sqrt
import re
from typing import Protocol, Sequence


class EmbeddingProvider(Protocol):
    model_id: str
    dimensions: int

    def embed(self, text: str) -> Sequence[float]: ...


_ALIASES = {
    "релиз": "release", "релиза": "release", "rollout": "release",
    "понедельник": "monday", "пятницу": "friday", "пятница": "friday",
    "переносим": "move", "перенос": "move", "moved": "move",
    "потому": "because", "smoke-test": "smoke",
}
_STOP = {"a", "an", "the", "to", "on", "of", "is", "was", "we", "did", "it",
         "and", "for", "in", "when", "what", "which", "why", "how", "our",
         "на", "в", "и", "что", "когда", "мы", "как", "почему", "это"}


def terms(text: str) -> list[str]:
    tokens = re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.casefold())
    return [_ALIASES.get(token, token) for token in tokens if token not in _STOP]


class HashEmbeddings:
    """A fixture-friendly hashed lexical baseline, not a learned semantic model."""

    model_id = "hashed-lexical-demo-v1"
    dimensions = 512

    def embed(self, text: str) -> tuple[float, ...]:
        vector = [0.0] * self.dimensions
        for token, count in Counter(terms(text)).items():
            digest = blake2b(token.encode(), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[slot] += count if digest[4] & 1 else -count
        norm = sqrt(sum(value * value for value in vector))
        return tuple(value / norm for value in vector) if norm else tuple(vector)
