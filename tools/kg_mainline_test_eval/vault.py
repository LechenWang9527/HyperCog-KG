"""Authorization gate and deterministic test-vault split guard (dev55/lock60 or full115).

Never imports evaluation metrics, HeldOut, or Validation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from tools.embedding_upgrade.data import ROOT, ROSTER, SOURCE
from tools.independent_cognitive_simulators.data import _indices_to_ranges, read_rows

from .registry import sha256_file

SPLIT_SEED = 20261215
DEV55_SIZE = 55
MODES = ("dev55", "full115")


@dataclass(frozen=True)
class AuthorizedSplit:
    mode: str
    train_uids: Tuple[int, ...]
    valid_uids: Tuple[int, ...]
    eval_uids: Tuple[int, ...]
    forbidden_uids: frozenset[int]
    vault_manifest_sha256: str | None


def load_verified_official_split(roster_path: Path = ROSTER) -> Tuple[List[int], List[int], List[int]]:
    """Load and validate the pairwise-disjoint 367 / 92 / 115 official student split."""
    raw = json.loads(Path(roster_path).read_text(encoding="utf-8-sig"))
    train, valid, test = [int(x) for x in raw["train"]], [int(x) for x in raw["valid"]], [int(x) for x in raw["test"]]
    if len(train) != 367 or len(valid) != 92 or len(test) != 115:
        raise ValueError(f"Unexpected official split sizes: {len(train)}/{len(valid)}/{len(test)}")
    if len(set(train)) != 367 or len(set(valid)) != 92 or len(set(test)) != 115:
        raise ValueError("Duplicate UID in official split")
    if set(train) | set(valid) | set(test) != set(range(574)):
        raise ValueError("Official split does not partition 0..573 cleanly")
    return train, valid, test


def _prefix_strata_features(test_uids: List[int], steps_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read strictly 80% prefix length & pass rate of test students for deterministic stratification."""
    ordered = sorted(int(u) for u in test_uids)
    pos = sorted({k for u in ordered for k in (u, u + 1)})
    offsets = read_rows(steps_path, _indices_to_ranges(pos), ("offsets",))["offsets"]
    lookup = dict(zip(pos, offsets))
    cuts = read_rows(steps_path, _indices_to_ranges(ordered), ("cut_steps",))["cut_steps"]
    lengths_full = np.asarray([int(lookup[u + 1] - lookup[u]) for u in ordered], dtype=np.int64)
    np.testing.assert_array_equal(cuts, np.floor(0.8 * lengths_full).astype(np.int64))
    ranges = [(int(lookup[u]), int(lookup[u] + c)) for u, c in zip(ordered, cuts)]
    ys = read_rows(steps_path, ranges, ("responses",))["responses"]
    pass_rates = np.empty(len(ordered), dtype=np.float64)
    cursor = 0
    for i, c in enumerate(cuts):
        c = int(c)
        seg = ys[cursor : cursor + c]
        cursor += c
        pass_rates[i] = float(seg.mean()) if c > 0 else 0.5
    order_map = {u: idx for idx, u in enumerate(ordered)}
    idx_arr = np.asarray([order_map[u] for u in test_uids], dtype=np.int64)
    return cuts[idx_arr].astype(np.int64), pass_rates[idx_arr]


def build_or_load_vault_split(
    test_uids: List[int],
    vault_path: Path,
    *,
    steps_path: Path = SOURCE / "original_steps.npz",
    dev_size: int = DEV55_SIZE,
    seed: int = SPLIT_SEED,
) -> Tuple[List[int], List[int], str]:
    """Create once (or strictly verify existing) stratified dev55/lock60 vault split."""
    if vault_path.exists():
        data = json.loads(vault_path.read_text(encoding="utf-8-sig"))
        dev = [int(u) for u in data["dev55_uids"]]
        lock = [int(u) for u in data["lock60_uids"]]
        if len(dev) != dev_size or len(lock) != len(test_uids) - dev_size:
            raise ValueError("Corrupted vault split sizes")
        if set(dev) & set(lock) or (set(dev) | set(lock)) != set(test_uids):
            raise ValueError("Vault split does not partition official test UIDs")
        return dev, lock, sha256_file(vault_path)

    cuts, rates = _prefix_strata_features(test_uids, steps_path)
    len_bin = np.digitize(cuts, np.quantile(cuts, [1 / 3, 2 / 3]))
    acc_bin = (rates >= float(np.median(rates))).astype(np.int64)
    strata = len_bin * 2 + acc_bin

    rng = np.random.default_rng(seed)
    n_total = len(test_uids)
    chosen_indices: List[int] = []
    buckets: Dict[int, List[int]] = {}
    for idx, st in enumerate(strata.tolist()):
        buckets.setdefault(int(st), []).append(idx)

    # Proportional stratified allocation with deterministic remainder rounding
    exact = {st: len(idxs) * dev_size / n_total for st, idxs in buckets.items()}
    alloc = {st: int(np.floor(v)) for st, v in exact.items()}
    rem = dev_size - sum(alloc.values())
    for st in sorted(buckets, key=lambda s: (-(exact[s] - alloc[s]), s))[:rem]:
        alloc[st] += 1

    for st in sorted(buckets):
        idxs = list(buckets[st])
        rng.shuffle(idxs)
        chosen_indices.extend(idxs[: alloc[st]])

    chosen_set = set(chosen_indices)
    # Preserve original test_uids order inside both partitions
    dev_uids = [u for i, u in enumerate(test_uids) if i in chosen_set]
    lock_uids = [u for i, u in enumerate(test_uids) if i not in chosen_set]
    assert len(dev_uids) == dev_size and len(lock_uids) == n_total - dev_size
    assert not (set(dev_uids) & set(lock_uids))

    vault_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split_seed": int(seed),
        "dev55_count": len(dev_uids),
        "lock60_count": len(lock_uids),
        "stratification": "3-quantile prefix cut_steps x 2-quantile prefix pass_rate (prefix-only)",
        "dev55_uids": dev_uids,
        "lock60_uids": lock_uids,
    }
    with vault_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return dev_uids, lock_uids, sha256_file(vault_path)


def authorize_eval_split(
    mode: str,
    *,
    authorize_test: bool,
    authorize_full_test: bool,
    out_root: Path,
    roster_path: Path = ROSTER,
    steps_path: Path = SOURCE / "original_steps.npz",
) -> AuthorizedSplit:
    """Enforce explicit test authorization and return allowed/forbidden UID sets."""
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode}. Expected one of {MODES}")
    if not authorize_test:
        raise PermissionError("Refusing to access held-out test data without --authorize-test")

    train, valid, test = load_verified_official_split(roster_path)
    if mode == "dev55":
        dev_uids, lock_uids, vault_sha = build_or_load_vault_split(
            test, out_root / "test_vault_split.json", steps_path=steps_path
        )
        return AuthorizedSplit(
            mode="dev55",
            train_uids=tuple(train),
            valid_uids=tuple(valid),
            eval_uids=tuple(dev_uids),
            forbidden_uids=frozenset(lock_uids),
            vault_manifest_sha256=vault_sha,
        )

    if not authorize_full_test:
        raise PermissionError(
            "Full 115 test evaluation requires both --authorize-test and --authorize-full-test"
        )
    return AuthorizedSplit(
        mode="full115",
        train_uids=tuple(train),
        valid_uids=tuple(valid),
        eval_uids=tuple(test),
        forbidden_uids=frozenset(),
        vault_manifest_sha256=None,
    )
