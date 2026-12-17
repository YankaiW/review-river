"""Embedder port and its adapters: a hashed bag-of-words fake and a local bge model."""

import math
import zlib
from collections.abc import Sequence
from typing import Protocol

from fastembed import TextEmbedding


class Embedder(Protocol):
    """Port: anything that turns texts into fixed-length vectors.

    Attributes
    ----------
    dim : int
        Length of every vector; must match the ``vector(dim)`` column.
    """

    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts.

        Parameters
        ----------
        texts : Sequence[str]
            Texts to embed, in order.

        Returns
        -------
        list[list[float]]
            One unit-norm vector of length ``dim`` per text, in the same order.
        """
        ...


class FakeEmbedder:
    """Deterministic embedder for tests, with no model download.

    Each word is hashed (CRC32, stable across runs) into one of ``dim``
    buckets and counted, then the vector is normalised. Texts that share words
    point the same way, so cosine similarity behaves sensibly in tests; word
    order is ignored and different words can share a bucket.

    Parameters
    ----------
    dim : int, optional
        Vector length. Default 384, the size of the schema's column.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts as normalised hashed word counts.

        Parameters
        ----------
        texts : Sequence[str]
            Texts to embed, in order.

        Returns
        -------
        list[list[float]]
            One vector of length ``dim`` per text. A text with no words gets
            the zero vector instead of dividing by zero.
        """
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dim
            for word in text.lower().split():
                vector[zlib.crc32(word.encode()) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in vector))
            if norm > 0:
                vector = [v / norm for v in vector]
            vectors.append(vector)

        return vectors


class FastEmbedEmbedder:
    """Local ONNX embedding model on the CPU via ``fastembed``; no API key.

    Parameters
    ----------
    model_name : str, optional
        fastembed model id. Default ``"BAAI/bge-small-en-v1.5"``: 384
        dimensions, normalised output, inputs truncated at 512 tokens. The
        model is downloaded (~70 MB) and cached on first use.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model = TextEmbedding(model_name)
        self.dim = 384

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts with the model.

        Parameters
        ----------
        texts : Sequence[str]
            Texts to embed, in order. Anything past 512 tokens is dropped
            silently.

        Returns
        -------
        list[list[float]]
            One unit-norm vector of length 384 per text, as plain lists.
        """
        return [v.tolist() for v in self._model.embed(list(texts))]
