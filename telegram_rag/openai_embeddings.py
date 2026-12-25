"""Opt-in adapter for an injected OpenAI embeddings client; the CLI stays offline."""

from math import isfinite
from typing import Any, Callable


class OpenAIEmbeddings:
    """Accept an SDK-compatible embeddings.create callable, without owning credentials."""

    _MODEL_DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }

    def __init__(
        self,
        create: Callable[..., Any],
        *,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        allow_text_transfer: bool = False,
    ):
        if model not in self._MODEL_DIMENSIONS:
            raise ValueError("Unsupported embedding model")
        if type(dimensions) is not int or not 1 <= dimensions <= self._MODEL_DIMENSIONS[model]:
            raise ValueError("Invalid embedding dimensions")
        if type(allow_text_transfer) is not bool:
            raise ValueError("Text transfer permission must be explicit")
        self._create = create
        self._model = model
        self._allow_text_transfer = allow_text_transfer
        self.dimensions = dimensions
        # Avoid mixing providers, model versions or vector sizes in the index.
        self.model_id = f"openai:{model}:{dimensions}"

    def embed(self, text: str) -> tuple[float, ...]:
        if not self._allow_text_transfer:
            raise PermissionError("External embedding text transfer is disabled")
        if not text.strip():
            return (0.0,) * self.dimensions
        try:
            response = self._create(
                model=self._model, input=text, dimensions=self.dimensions,
                encoding_format="float",
            )
        except Exception:
            # Do not surface provider exception bodies containing request text.
            raise RuntimeError("Embedding provider request failed") from None
        try:
            entries = response.data
            if len(entries) != 1 or entries[0].index != 0:
                raise ValueError
            values = entries[0].embedding
            if len(values) != self.dimensions or not all(
                type(v) in (float, int) and isfinite(v) for v in values
            ):
                raise ValueError
            return tuple(float(v) for v in values)
        except (AttributeError, TypeError, ValueError, OverflowError, IndexError):
            raise ValueError("Invalid embedding provider response") from None
