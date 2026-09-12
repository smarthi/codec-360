"""In-memory content index and query interface.

A reference implementation only -- swap in a real vector store (FAISS,
pgvector, ...) for anything beyond a handful of items. The `add`/`query`
interface is what the retrieval claim rests on, not the storage backend.
"""

from __future__ import annotations

from .pooling import MultiVectorRepresentation
from .similarity import same_index_similarity

__all__ = ["ContentIndex"]


class ContentIndex:
    def __init__(self, similarity_fn=same_index_similarity) -> None:
        self.similarity_fn = similarity_fn
        self._items: dict[str, MultiVectorRepresentation] = {}

    def add(self, item_id: str, representation: MultiVectorRepresentation) -> None:
        self._items[item_id] = representation

    def query(self, query_representation: MultiVectorRepresentation, top_k: int = 5):
        """Rank indexed items by similarity to a query representation built
        by the same pipeline.
        """
        scored = [
            (item_id, self.similarity_fn(query_representation, rep))
            for item_id, rep in self._items.items()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
