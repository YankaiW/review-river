"""Unit tests for ``review_river.embedder``."""

import math

import pytest

from review_river.embedder import FakeEmbedder, FastEmbedEmbedder


def dot(a: list[float], b: list[float]) -> float:
    """Dot product; equals cosine similarity for unit vectors."""
    return sum(x * y for x, y in zip(a, b, strict=True))


class TestFakeEmbedder:
    """Deterministic hashed bag-of-words vectors for tests."""

    def test_one_vector_of_dim_per_text(self) -> None:
        """Each text gets one vector of length ``dim``."""
        vectors = FakeEmbedder(dim=16).embed(["a b", "c"])

        assert len(vectors) == 2
        assert all(len(v) == 16 for v in vectors)

    def test_same_text_same_vector(self) -> None:
        """Embedding is deterministic across calls."""
        embedder = FakeEmbedder()

        assert embedder.embed(["game crashes"]) == embedder.embed(["game crashes"])

    def test_vectors_have_unit_norm(self) -> None:
        """Vectors are normalised, so a dot product is a cosine similarity."""
        (v,) = FakeEmbedder().embed(["game crashes on startup"])

        assert math.isclose(dot(v, v), 1.0)

    def test_shared_words_mean_closer(self) -> None:
        """A text sharing words with the query scores higher than one sharing none."""
        q, near, far = FakeEmbedder().embed(
            ["game crashes on startup", "crashes on startup again", "too expensive"]
        )

        assert dot(q, near) > dot(q, far)

    def test_word_order_does_not_matter(self) -> None:
        """A bag of words: reordering the words gives the same vector."""
        embedder = FakeEmbedder()

        assert embedder.embed(["game crashes on startup"]) == embedder.embed(
            ["startup on crashes game"]
        )


@pytest.fixture(scope="class")
def bge() -> FastEmbedEmbedder:
    """One real model for the whole class; downloads ~70 MB on first use."""
    return FastEmbedEmbedder()


@pytest.mark.model
class TestFastEmbedEmbedder:
    """The real bge-small model: shape, normalization and meaning."""

    def test_vectors_have_dim_384(self, bge: FastEmbedEmbedder) -> None:
        """Each text gets one vector, as long as ``dim`` and the schema's ``vector(384)``."""
        vectors = bge.embed(["game crashes on startup", "too expensive"])

        assert len(vectors) == 2
        assert all(len(v) == bge.dim == 384 for v in vectors)

    def test_vectors_have_unit_norm(self, bge: FastEmbedEmbedder) -> None:
        """bge returns normalized vectors, so a dot product is cosine similarity."""
        (v,) = bge.embed(["game crashes on startup"])

        assert math.isclose(dot(v, v), 1.0, rel_tol=1e-5)

    def test_meaning_without_shared_words(self, bge: FastEmbedEmbedder) -> None:
        """A paraphrase with no shared words scores higher than an unrelated text."""
        q, near, far = bge.embed(
            ["game crashes on startup", "it closes itself right at launch", "too expensive"]
        )

        assert dot(q, near) > dot(q, far)
