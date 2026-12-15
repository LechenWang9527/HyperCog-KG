"""Model-side data types and frozen row names, with no evaluator dependencies."""

from dataclasses import dataclass

import numpy as np

# Frozen order in tools.seq_baselines.merge_final_table.NAMES.
# Keep the snapshot here so model-side imports never initialize scoring code.
SEQ_19_NAMES = (
    "Random", "MostPop", "ItemKNN", "BPR-MF", "LightGCN",
    "ItemKNN_error", "BPR-MF_error", "LightGCN_error",
    "D_FPKC", "D_FPKC+G_Q", "frozen", "uniform", "aligned",
    "GRU4Rec", "SASRec", "BERT4Rec", "GRU4Rec_resp", "SASRec_resp", "BERT4Rec_resp",
)
KG_EDU_NAMES = (
    "KG4EER Origin (prefix)", "NR4DER (inductive)",
    "MulOER-SAN (offline reimplementation)",
)
ALL_22_NAMES = (*SEQ_19_NAMES, *KG_EDU_NAMES)
PROTOCOLS = ("all-729", "unseen-only")
METRICS = ("ACC@10", "ACC@20", "RPA@10", "RPA@20")
BOOTSTRAP_SEED = 20261124
DRAWS = 10_000
N_ITEMS = 1084
N_KC = 112
N_POOL = 729


@dataclass(frozen=True)
class RawStepStream:
    questions: np.ndarray
    responses: np.ndarray
    tags: np.ndarray
    timestamps: np.ndarray
    source_rows: np.ndarray

    def __post_init__(self):
        n = len(self.questions)
        fields = self.questions, self.responses, self.timestamps, self.source_rows
        if any(a.shape != (n,) or a.dtype.kind not in "iu" for a in fields):
            raise ValueError("Expected integer step-aligned fields")
        if np.any((self.questions < 0) | (self.questions >= N_ITEMS)):
            raise ValueError("Raw steps must use original item IDs")
        if len(np.unique(self.source_rows)) != n:
            raise ValueError("Duplicate original step: aggregate its KC tags before loading")
        if self.tags.ndim != 2 or self.tags.shape[0] != n or self.tags.dtype.kind not in "biu":
            raise ValueError("Tags must have one multihot row per original step")
        if np.any(self.tags > 1) or np.any(self.tags < 0):
            raise ValueError("Step KC tags must be binary")
        if not np.isin(self.responses, [0, 1]).all():
            raise ValueError("Responses must be binary")

    def __len__(self):
        return len(self.questions)

    def slice(self, start, stop):
        return RawStepStream(
            self.questions[start:stop], self.responses[start:stop], self.tags[start:stop],
            self.timestamps[start:stop], self.source_rows[start:stop],
        )


@dataclass(frozen=True)
class CollapsedRunStream:
    questions: np.ndarray
    responses: np.ndarray
    tags: np.ndarray
    step_offsets: np.ndarray

    def __len__(self):
        return len(self.questions)


@dataclass(frozen=True)
class FrozenBank:
    pool: np.ndarray
    q: np.ndarray

    def __post_init__(self):
        if (self.pool.shape != (N_POOL,) or self.pool.dtype.kind not in "iu"
                or not np.all(self.pool[1:] > self.pool[:-1])
                or self.pool[0] < 0 or self.pool[-1] >= N_ITEMS):
            raise ValueError("Expected 729 unique ascending original item IDs")
        if self.q.shape != (N_ITEMS, N_KC) or self.q.dtype.kind not in "biu":
            raise ValueError("Expected binary 1084 × 112 static Q")
        if np.any(self.q > 1) or np.any(self.q < 0) or not self.q[self.pool].any(axis=1).all():
            raise ValueError("Q must be binary and every pool item must have a KC")


@dataclass(frozen=True)
class QueryPrefix:
    uids: np.ndarray
    steps: tuple[RawStepStream, ...]
    runs: tuple[CollapsedRunStream, ...]
    bank: FrozenBank


@dataclass(frozen=True)
class TrainPrefix(QueryPrefix):
    """Train-only prefix batch supplied to a fitting entry point."""


@dataclass(frozen=True)
class CandidateList:
    uid: int
    protocol: str
    item_ids: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class Ranking:
    uids: np.ndarray
    pool: np.ndarray
    protocol: str
    excluded_mask: np.ndarray
    top20: np.ndarray

    @property
    def top10(self):
        return self.top20[:, :10]
