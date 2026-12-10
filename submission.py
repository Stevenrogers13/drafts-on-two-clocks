from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engine_batched
from engine_batched import BatchedEngine

OPTIMIZED_MARGIN = 0.05   # redo a user's step alone if the top-2 scores are this close
ABLATION_MARGIN = 0.0     # guard off: never redo


class _MarginBatchedEngine(BatchedEngine):
    """Batched writing; each engine carries its own tie margin."""

    def __init__(self, context, margin):
        super().__init__(context)
        self.margin = margin

    def _write_batch(self, writers, emit):
        engine_batched.TIE_MARGIN = self.margin
        return super()._write_batch(writers, emit)


def make_engine(context, variant):
    if variant == "optimized":
        return _MarginBatchedEngine(context, OPTIMIZED_MARGIN)
    if variant == "ablation":
        return _MarginBatchedEngine(context, ABLATION_MARGIN)
    raise ValueError(f"unknown variant: {variant}")
