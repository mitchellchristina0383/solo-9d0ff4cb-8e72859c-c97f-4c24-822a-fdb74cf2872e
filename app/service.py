"""Service layer: per-row adapter leasing and prediction.

Rows are evaluated strictly in input order, one row at a time, each row
leasing the adapter it names.  A row's slot is released right after its
logits are computed, which is what lets one batch use more adapters than the
residency cap while producing exactly the same numbers as row-at-a-time
inference.
"""

from __future__ import annotations

import logging
import time
import uuid

import numpy as np

from .adapters import AdapterLoadError, AdapterStore
from .model import LinearClassifier

logger = logging.getLogger(__name__)


class BatchError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        adapter: str | None = None,
        index: int | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.adapter = adapter
        self.index = index


class Predictor:
    def __init__(self, base: LinearClassifier, store: AdapterStore, labels: list[str]):
        self._base = base
        self._store = store
        self._labels = labels

    @property
    def n_features(self) -> int:
        return self._base.n_features

    @property
    def store(self) -> AdapterStore:
        return self._store

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    async def predict_batch(
        self,
        items: list[tuple[str, list[float], str | None]],
        *,
        return_probabilities: bool,
    ) -> tuple[list[dict], dict[str, float]]:
        items = list(items)
        # Validate the whole batch before taking the first lease.  Otherwise a
        # bad row late in the batch would fail only after earlier rows had
        # already loaded/pinned adapters, mutating residency for a request
        # that is rejected as a whole.
        vectors = [
            self._validate_row(index, adapter, features)
            for index, (adapter, features, _external_id) in enumerate(items)
        ]

        started = time.perf_counter()
        residency_wait_s = 0.0
        compute_s = 0.0
        results: list[dict] = []

        for index, ((adapter, _features, external_id), vector) in enumerate(
            zip(items, vectors)
        ):
            wait_start = time.perf_counter()
            try:
                async with self._store.lease(adapter) as weights:
                    residency_wait_s += time.perf_counter() - wait_start
                    compute_start = time.perf_counter()
                    # Finite inputs may still overflow to inf; the finiteness
                    # check below turns that into a 400 instead of a 500.
                    with np.errstate(over="ignore", invalid="ignore"):
                        logits = self._base.logits(vector, weights)
                    logits_finite = bool(np.all(np.isfinite(logits)))
                    label = int(np.argmax(logits))
                    probs = (
                        self._softmax(logits)
                        if return_probabilities and logits_finite
                        else None
                    )
                    compute_s += time.perf_counter() - compute_start
            except AdapterLoadError as exc:
                raise BatchError(
                    "adapter_load_failed",
                    str(exc),
                    adapter=exc.adapter,
                    index=index,
                ) from exc

            if not logits_finite:
                # Finite inputs can still overflow float64 in the matmul
                # (e.g. 1e308 * 1e308).  Reject before the response goes
                # through JSON encoding, but do so outside the lease so this
                # row's pin is already released.
                raise BatchError(
                    "invalid_features",
                    f"row {index}: finite features overflowed the model output",
                    adapter=adapter,
                    index=index,
                )

            result = {
                "index": index,
                "external_id": external_id,
                "adapter": adapter,
                "label": label,
                "label_name": self._labels[label],
                "logits": [float(x) for x in logits],
            }
            if probs is not None:
                result["probabilities"] = [float(x) for x in probs]
            results.append(result)

        timing = {
            "total_ms": round((time.perf_counter() - started) * 1000, 3),
            "residency_wait_ms": round(residency_wait_s * 1000, 3),
            "compute_ms": round(compute_s * 1000, 3),
        }
        return results, timing

    def _validate_row(
        self, index: int, adapter: str, features: list[float]
    ) -> np.ndarray:
        """Shape + finiteness check; runs before any adapter is leased."""
        try:
            vector = np.asarray(features, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise BatchError(
                "invalid_features",
                f"row {index}: features are not numeric ({exc})",
                adapter=adapter,
                index=index,
            ) from exc
        if vector.ndim != 1 or vector.shape[0] != self._base.n_features:
            raise BatchError(
                "invalid_features",
                f"row {index}: expected {self._base.n_features} features, "
                f"got {vector.shape[0] if vector.ndim == 1 else vector.shape}",
                adapter=adapter,
                index=index,
            )
        if not np.all(np.isfinite(vector)):
            bad = int(np.flatnonzero(~np.isfinite(vector))[0])
            value = float(vector[bad])
            raise BatchError(
                "invalid_features",
                f"row {index}: feature at position {bad} is not finite ({value!r})",
                adapter=adapter,
                index=index,
            )
        return vector

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)


def new_batch_id() -> str:
    return uuid.uuid4().hex
