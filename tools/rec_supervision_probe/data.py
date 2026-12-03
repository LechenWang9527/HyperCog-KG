"""Whitelist-only data access for the training-student supervision probe.

Only the 367 authorized training students from ``student_split.json`` are ever
materialized.  Arrays that mix students read row spans from the byte stream,
so validation and held-out rows are never loaded into memory.  No evaluation,
baseline or held-out module is imported anywhere in this package.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"

SPLIT_PATH = RUNS / "pkc_step_set_20261029/student_split.json"
STEPS_PATH = RUNS / "cogeer_cms_fpkc_20261102/original_steps.npz"
Q_PATH = ROOT / "data/processed/kg4ex_algebra/Q.csv"
POOL_PATH = RUNS / "kg_edu_baselines_20261124/inputs/pool_729.json"
GRAPH_DIR = RUNS / "semantic_fpkc_20261113/graphs/control"
REC_PATH = GRAPH_DIR / "rec_edges.json"
ENTITIES_PATH = GRAPH_DIR / "entities.dict"
RELATIONS_PATH = GRAPH_DIR / "relations.dict"
CONTENT_PATH = RUNS / "content_local_probe_20261104/content.npz"
MASTERY_PATH = RUNS / "cogeer_cms_fpkc_20261102/baseline_rasch/vectors.npy"
DEMAND_PATH = RUNS / "semantic_fpkc_20261113/vectors/control.npy"
EFR_PATH = RUNS / "cogeer_cms_fpkc_20261102/forgetting_prefix.npz"
FROZEN_DIR = RUNS / "semantic_fpkc_20261113/embeddings_full/control"
UPGRADE_DIR = RUNS / "embedding_upgrade_20261124"

N_STUDENTS = 574
N_ITEMS = 1084
N_KCS = 112
N_TRAIN = 367
N_ENTITIES = N_STUDENTS + N_KCS + N_ITEMS
SEEDS = (42, 43, 44)


def _read_header(stream) -> Tuple[Tuple[int, ...], np.dtype, int]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported npy version: {version}")
    if fortran or dtype.hasobject:
        raise ValueError("Fortran-ordered or object arrays are not supported")
    return shape, dtype, stream.tell()


def read_npy_rows(path: Path, rows: Sequence[int]) -> np.ndarray:
    """Materialize only the requested rows of a C-ordered ``.npy`` file."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1:
        raise ValueError("rows must be one-dimensional")
    if len(np.unique(rows)) != len(rows):
        raise ValueError("Duplicate authorized row indices")
    if len(rows) == 0:
        raise ValueError("Empty row selection")
    with Path(path).open("rb") as stream:
        shape, dtype, start = _read_header(stream)
        if rows.min() < 0 or rows.max() >= shape[0]:
            raise IndexError(f"Row selection outside array bounds: {path}")
        step = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        out = np.empty((len(rows),) + tuple(shape[1:]), dtype=dtype)
        order = np.argsort(rows, kind="stable")
        ordered = rows[order]
        cuts = np.flatnonzero(np.diff(ordered) != 1) + 1
        begins = np.r_[0, cuts]
        ends = np.r_[cuts, len(ordered)]
        for begin, end in zip(begins, ends):
            first = int(ordered[begin])
            last = int(ordered[end - 1]) + 1
            stream.seek(start + first * step)
            size = (last - first) * step
            buf = stream.read(size)
            if len(buf) != size:
                raise IOError(f"Short read from {path}")
            chunk = np.frombuffer(buf, dtype=dtype).reshape((last - first,) + tuple(shape[1:]))
            out[order[begin:end]] = chunk
    return out


def read_npz_ranges(
    path: Path,
    member: str,
    ranges: Sequence[Tuple[int, int]],
    audit: Optional[List[Tuple[str, int, int]]] = None,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Read ascending half-open row ranges of one ``.npz`` member only.

    The nested ``.npy`` stream is seeked to each requested span; rows outside
    the requested spans are never materialized as arrays.
    """
    name = member if member.endswith(".npy") else member + ".npy"
    cleaned = sorted((int(a), int(b)) for a, b in ranges if int(b) > int(a))
    for left, right in zip(cleaned, cleaned[1:]):
        if left[1] > right[0]:
            raise ValueError("Overlapping npz ranges are not supported")
    parts: Dict[Tuple[int, int], np.ndarray] = {}
    with zipfile.ZipFile(path) as archive:
        with archive.open(name, "r") as stream:
            shape, dtype, start = _read_header(stream)
            step = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
            for first, last in cleaned:
                if first < 0 or last > shape[0]:
                    raise IndexError(f"Range {first}:{last} outside {member} bounds")
                stream.seek(start + first * step)
                size = (last - first) * step
                buf = stream.read(size)
                if len(buf) != size:
                    raise IOError(f"Short read from {path}::{member}")
                parts[(first, last)] = np.frombuffer(buf, dtype=dtype).reshape(
                    (last - first,) + tuple(shape[1:])
                )
                if audit is not None:
                    audit.append((member, first, last))
    return parts


def load_split(path: Path = SPLIT_PATH) -> Tuple[List[int], List[int], List[int]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    train = [int(x) for x in payload["train"]]
    valid = [int(x) for x in payload["valid"]]
    test = [int(x) for x in payload["test"]]
    for name, ids in (("train", train), ("valid", valid), ("test", test)):
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate uid in split[{name}]")
        if min(ids) < 0 or max(ids) >= N_STUDENTS:
            raise ValueError(f"split[{name}] outside 0..{N_STUDENTS - 1}")
    if len(train) != N_TRAIN:
        raise ValueError(f"Expected {N_TRAIN} training students, got {len(train)}")
    if set(train) & set(valid) or set(train) & set(test) or set(valid) & set(test):
        raise ValueError("Official split partitions overlap")
    union = sorted(set(train) | set(valid) | set(test))
    if union != list(range(N_STUDENTS)):
        raise ValueError("Official split does not cover 0..573 exactly once")
    return sorted(train), sorted(valid), sorted(test)


def load_train_steps(
    path: Path = STEPS_PATH,
    train_uids: Sequence[int] = (),
    requested_uids: Optional[Iterable[int]] = None,
    audit: Optional[List[Tuple[str, int, int]]] = None,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Load step arrays for authorized training students only."""
    train_uids = [int(u) for u in train_uids]
    if len(train_uids) != N_TRAIN or len(set(train_uids)) != N_TRAIN:
        raise ValueError("The authorized training roster must contain 367 unique uids")
    train_set = set(train_uids)
    requested = sorted(set(int(u) for u in (requested_uids if requested_uids is not None else train_uids)))
    for uid in requested:
        if uid not in train_set:
            raise PermissionError(f"Refusing to read non-training student row {uid}")
    boundary_rows = sorted(set(requested) | {uid + 1 for uid in requested})
    offset_parts = read_npz_ranges(
        path, "offsets", [(row, row + 1) for row in boundary_rows], audit
    )
    offsets = {row: int(offset_parts[(row, row + 1)][0]) for row in boundary_rows}
    cut_parts = read_npz_ranges(
        path, "cut_steps", [(uid, uid + 1) for uid in requested], audit
    )
    cuts = {uid: int(cut_parts[(uid, uid + 1)][0]) for uid in requested}
    ranges = []
    for uid in requested:
        first, last = offsets[uid], offsets[uid + 1]
        length = last - first
        expected = (4 * length) // 5
        if cuts[uid] != expected:
            raise ValueError(f"cut_steps[{uid}]={cuts[uid]} != (4*length)//5={expected}")
        ranges.append((first, last))
    members = ("questions", "responses", "tags", "timestamps")
    collected = {
        name: read_npz_ranges(path, name, ranges, audit) for name in members
    }
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for uid, span in zip(requested, ranges):
        first, last = span
        block = {name: collected[name][span] for name in members}
        for name in members:
            if block[name].shape[0] != last - first:
                raise ValueError(f"Truncated {name} block for uid {uid}")
        block["prefix_end"] = int(cuts[uid])
        block["length"] = last - first
        out[uid] = block
    return out


@dataclass(frozen=True)
class Run:
    item: int
    start_step: int
    end_step: int
    n_steps: int
    acc: float
    kc_mask: np.ndarray


def collapse_runs(
    questions: np.ndarray,
    responses: np.ndarray,
    tags: np.ndarray,
    start: int,
    stop: int,
) -> List[Run]:
    """Fold consecutive identical items into item-level runs.

    A run keeps its absolute step span, its mean response accuracy and the
    knowledge-point mask of the item.  A single-step run is counted once and
    multi-KC items are not double counted.  The final run is always kept.
    """
    start, stop = int(start), int(stop)
    if start < 0 or stop < start or stop > len(questions):
        raise IndexError("Invalid run slice")
    if len(responses) != len(questions) or len(tags) != len(questions):
        raise ValueError("Step arrays are not aligned")
    if start == stop:
        return []
    items = questions[start:stop]
    answers = responses[start:stop]
    boundaries = np.flatnonzero(np.diff(items) != 0) + 1
    begins = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(items)]
    runs: List[Run] = []
    for begin, end in zip(begins, ends):
        body = answers[begin:end]
        mask = tags[start + begin] == 1
        runs.append(
            Run(
                item=int(items[begin]),
                start_step=start + int(begin),
                end_step=start + int(end) - 1,
                n_steps=int(end - begin),
                acc=float(body.mean()),
                kc_mask=mask,
            )
        )
    if sum(run.n_steps for run in runs) != stop - start:
        raise ValueError("Run folding lost steps")
    return runs


def load_entity_ids(path: Path = ENTITIES_PATH) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, value = line.split("\t")
        mapping[value] = int(key)
    if len(mapping) != N_ENTITIES:
        raise ValueError(f"Expected {N_ENTITIES} entities, got {len(mapping)}")
    return mapping


def load_relation_ids(path: Path = RELATIONS_PATH) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, value = line.split("\t")
        mapping[value] = int(key)
    return mapping


def load_frozen_entities(
    seed: int,
    entity_ids: Sequence[int],
    train_uids: Sequence[int],
    path: Optional[Path] = None,
) -> np.ndarray:
    """Read only whitelisted rows of the 1770-row frozen embedding table."""
    target = Path(path) if path is not None else FROZEN_DIR / f"seed{seed}/entity_embedding.npy"
    return load_entity_rows(target, entity_ids, train_uids)


def assert_train_entity_ids(entity_ids: Sequence[int], train_uids: Sequence[int]) -> None:
    train_set = {int(u) for u in train_uids}
    for entity_id in entity_ids:
        entity_id = int(entity_id)
        if 0 <= entity_id < N_STUDENTS and entity_id not in train_set:
            raise PermissionError(f"Refusing to read non-training student entity {entity_id}")


def load_entity_rows(path: Path, entity_ids: Sequence[int], train_uids: Sequence[int]) -> np.ndarray:
    ids = sorted(int(e) for e in entity_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate entity ids requested")
    assert_train_entity_ids(ids, train_uids)
    return read_npy_rows(path, ids)


def load_upgrade_entities(
    group: str,
    seed: int,
    entity_ids: Sequence[int],
    train_uids: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the already-restricted aligned/uniform tables (train + kc + ex)."""
    if group not in {"aligned", "uniform"}:
        raise ValueError(f"Unknown upgrade group: {group}")
    path = UPGRADE_DIR / group / f"seed{seed}/embeddings.npz"
    with np.load(path, allow_pickle=False) as payload:
        ids = np.asarray(payload["entity_ids"], dtype=np.int64)
        entity = np.asarray(payload["entity"])
        relation = np.asarray(payload["relation"])
    assert_train_entity_ids(ids, train_uids)
    wanted = np.asarray(sorted(int(e) for e in entity_ids), dtype=np.int64)
    if len(wanted) != len(np.unique(wanted)):
        raise ValueError("Duplicate entity ids requested")
    if not np.array_equal(np.sort(wanted), wanted):
        raise ValueError("Entity ids must be sorted")
    if not np.array_equal(ids, wanted):
        raise ValueError("Upgrade embedding table is not restricted to the authorized entity set")
    return entity, relation


@dataclass
class ProbeData:
    train_uids: List[int]
    q: np.ndarray
    pool: np.ndarray
    rec_edges: Dict[str, List[int]]
    runs: Dict[int, Tuple[List[Run], List[Run]]]
    prefix_seen: Dict[int, set]
    mastery: np.ndarray
    demand: np.ndarray
    efr: np.ndarray
    content_weights: np.ndarray
    training_instances: np.ndarray
    entities: Dict[str, int]
    relations: Dict[str, int]
    pop_step: np.ndarray = field(init=False)
    pop_run: np.ndarray = field(init=False)

    def __post_init__(self):
        n_items = self.q.shape[0]
        pop = np.zeros(n_items, dtype=np.int64)
        pop_run = np.zeros(n_items, dtype=np.int64)
        for uid in self.train_uids:
            prefix, _ = self.runs[uid]
            for run in prefix:
                pop[run.item] += run.n_steps
                pop_run[run.item] += 1
        self.pop_step = pop
        self.pop_run = pop_run


def load_all(root: Path = ROOT) -> ProbeData:
    root = Path(root)
    train, valid, test = load_split(root / SPLIT_PATH.relative_to(ROOT))
    del valid, test

    q = np.loadtxt(root / Q_PATH.relative_to(ROOT), delimiter=",", dtype=np.uint8)
    if q.shape != (N_ITEMS, N_KCS) or np.any(q.sum(axis=1) == 0):
        raise ValueError("Unexpected Q matrix")
    pool = np.asarray(json.loads((root / POOL_PATH.relative_to(ROOT)).read_text(encoding="utf-8")), dtype=np.int64)
    if len(pool) != 729 or pool.min() < 0 or pool.max() >= N_ITEMS or len(np.unique(pool)) != 729:
        raise ValueError("Unexpected candidate pool")
    rec_edges = json.loads((root / REC_PATH.relative_to(ROOT)).read_text(encoding="utf-8"))
    if set(rec_edges) != {str(u) for u in train}:
        raise ValueError("rec_edges.json does not cover exactly the training students")

    steps = load_train_steps(root / STEPS_PATH.relative_to(ROOT), train)
    runs: Dict[int, Tuple[List[Run], List[Run]]] = {}
    prefix_seen: Dict[int, set] = {}
    for uid in train:
        block = steps[uid]
        cut = block["prefix_end"]
        prefix = collapse_runs(block["questions"], block["responses"], block["tags"], 0, cut)
        suffix = collapse_runs(
            block["questions"], block["responses"], block["tags"], cut, block["length"]
        )
        runs[uid] = (prefix, suffix)
        prefix_seen[uid] = {run.item for run in prefix}

    mastery = read_npy_rows(root / MASTERY_PATH.relative_to(ROOT), train)
    demand = read_npy_rows(root / DEMAND_PATH.relative_to(ROOT), train)
    if mastery.shape != (N_TRAIN, N_KCS) or demand.shape != (N_TRAIN, N_KCS):
        raise ValueError("Unexpected mastery/demand shape")
    efr_parts = read_npz_ranges(
        root / EFR_PATH.relative_to(ROOT), "EFR", [(uid, uid + 1) for uid in train]
    )
    efr = np.concatenate([efr_parts[(uid, uid + 1)] for uid in train], axis=0)
    if efr.shape != (N_TRAIN, N_ITEMS):
        raise ValueError("Unexpected EFR shape")

    with np.load(root / CONTENT_PATH.relative_to(ROOT), allow_pickle=False) as payload:
        content_weights = np.asarray(payload["weights"], dtype=np.float64)
        training_instances = np.asarray(payload["training_instances"], dtype=np.int64)
    if content_weights.shape != (N_ITEMS, N_KCS):
        raise ValueError("Unexpected content weight shape")

    return ProbeData(
        train_uids=train,
        q=q,
        pool=pool,
        rec_edges=rec_edges,
        runs=runs,
        prefix_seen=prefix_seen,
        mastery=mastery,
        demand=demand,
        efr=efr,
        content_weights=content_weights,
        training_instances=training_instances,
        entities=load_entity_ids(root / ENTITIES_PATH.relative_to(ROOT)),
        relations=load_relation_ids(root / RELATIONS_PATH.relative_to(ROOT)),
    )
