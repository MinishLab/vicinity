from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from hnswlib import Index as HnswIndex
from numpy import typing as npt

from vicinity.backends.base import AbstractBackend, BaseArgs
from vicinity.datatypes import Backend, QueryResult
from vicinity.utils import Metric


@dataclass
class HNSWArgs(BaseArgs):
    dim: int = 0
    metric: Metric = Metric.COSINE
    ef_construction: int = 200
    m: int = 16


class HNSWBackend(AbstractBackend[HNSWArgs]):
    argument_class = HNSWArgs
    supported_metrics = {Metric.COSINE, Metric.EUCLIDEAN}
    inverse_metric_mapping = {
        Metric.COSINE: "cosine",
        Metric.EUCLIDEAN: "l2",
    }

    def __init__(
        self,
        index: HnswIndex,
        arguments: HNSWArgs,
    ) -> None:
        """Initialize the backend using vectors."""
        super().__init__(arguments)
        self.index = index

    @classmethod
    def from_vectors(
        cls: type[HNSWBackend],
        vectors: npt.NDArray,
        metric: str | Metric,
        ef_construction: int,
        m: int,
        **kwargs: Any,
    ) -> HNSWBackend:
        """Create a new instance from vectors."""
        metric_enum = Metric.from_string(metric)

        if metric_enum not in cls.supported_metrics:
            raise ValueError(f"Metric '{metric_enum.value}' is not supported by HNSWBackend.")

        # Map Metric to HNSW's space parameter
        metric = cls._map_metric_to_string(metric_enum)
        dim = vectors.shape[1]
        index = HnswIndex(space=metric, dim=dim)
        index.init_index(max_elements=vectors.shape[0], ef_construction=ef_construction, M=m)
        index.add_items(vectors)
        arguments = HNSWArgs(dim=dim, metric=metric_enum, ef_construction=ef_construction, m=m)
        return HNSWBackend(index, arguments=arguments)

    @property
    def backend_type(self) -> Backend:
        """The type of the backend."""
        return Backend.HNSW

    @property
    def dim(self) -> int:
        """Get the dimension of the space."""
        return self.index.dim

    def __len__(self) -> int:
        """Get the number of vectors."""
        return self.index.get_current_count()

    @classmethod
    def load(cls: type[HNSWBackend], path: Path) -> HNSWBackend:
        """Load the vectors from a path."""
        index_path = path / "index.bin"
        arguments = HNSWArgs.load(path / "arguments.json")
        mapped_metric = cls.inverse_metric_mapping[arguments.metric]
        index = HnswIndex(space=mapped_metric, dim=arguments.dim)
        index.load_index(str(index_path))
        return cls(index, arguments=arguments)

    def save(self, path: Path) -> None:
        """Save the vectors to a path."""
        index_path = path / "index.bin"
        self.index.save_index(str(index_path))
        self.arguments.dump(path / "arguments.json")

    def query(self, vectors: npt.NDArray, k: int) -> QueryResult:
        """Query the backend."""
        k = min(k, len(self))
        indices, distances = self.index.knn_query(vectors, k)
        if self.arguments.metric == Metric.EUCLIDEAN:
            # hnswlib returns squared Euclidean distances.
            distances = np.sqrt(distances)
        return list(zip(indices, distances))

    def insert(self, vectors: npt.NDArray) -> None:
        """Insert vectors into the backend."""
        # hnswlib does not grow the index on its own, and it is created with room for the initial vectors only.
        required = len(self) + len(vectors)
        if required > self.index.get_max_elements():
            self.index.resize_index(required)
        self.index.add_items(vectors)

    def delete(self, indices: list[int]) -> None:
        """Delete vectors from the backend."""
        raise NotImplementedError("Deletion is not supported in HNSW backend.")

    def threshold(self, vectors: npt.NDArray, threshold: float, max_k: int) -> QueryResult:
        """Threshold the backend."""
        out: QueryResult = []
        for x, y in self.query(vectors, max_k):
            mask = y < threshold
            out.append((x[mask], y[mask]))

        return out
