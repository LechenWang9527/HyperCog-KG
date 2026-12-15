"""Ranking helpers for frozen aligned and collaborative-filtering baselines."""

import numpy as np


_TOP_LIMIT = 20
_PAD = -1


def _scores3(scores):
    values = np.asarray(scores)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3:
        raise ValueError("scores must have shape [users, items] or [seeds, users, items]")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    return values


def _pool(pool, n_items):
    items = np.asarray(pool)
    if items.ndim != 1 or len(items) != n_items:
        raise ValueError("pool must be one-dimensional and match the score item axis")
    if not np.issubdtype(items.dtype, np.integer):
        if not np.equal(items, np.floor(items)).all():
            raise ValueError("pool item IDs must be integers")
        items = items.astype(np.int64)
    if np.any(items < 0) or len(np.unique(items)) != len(items):
        raise ValueError("pool item IDs must be unique and non-negative")
    return items


def _mask(mask, n_users, n_items):
    if mask is None:
        return np.zeros((n_users, n_items), dtype=bool)
    excluded = np.asarray(mask, dtype=bool)
    if excluded.shape != (n_users, n_items):
        raise ValueError("mask must have shape [users, items]; True means excluded")
    return excluded


def _k(k):
    k = int(k)
    if k < 1 or k > _TOP_LIMIT:
        raise ValueError(f"k must be between 1 and {_TOP_LIMIT}")
    return k


def cf_top(scores, pool, mask=None, k=20):
    """Fuse model rankings by (median rank, mean rank, item ID).

    Tied scores are ordered by ascending item ID within each seed. Excluded
    candidates are removed before ranking. Rows with fewer than ``k`` eligible
    items are padded with ``-1``; no excluded item is used to fill a row.
    """
    values = _scores3(scores)
    n_seeds, n_users, n_items = values.shape
    items = _pool(pool, n_items)
    excluded = _mask(mask, n_users, n_items)
    k = _k(k)

    ranks = np.zeros((n_seeds, n_users, n_items), dtype=np.int32)
    for seed in range(n_seeds):
        for user in range(n_users):
            eligible = np.flatnonzero(~excluded[user])
            if not len(eligible):
                continue
            order = np.lexsort((items[eligible], -values[seed, user, eligible]))
            ranks[seed, user, eligible[order]] = np.arange(len(eligible), dtype=np.int32)

    top = np.full((n_users, k), _PAD, dtype=items.dtype)
    for user in range(n_users):
        eligible = np.flatnonzero(~excluded[user])
        if not len(eligible):
            continue
        median = np.median(ranks[:, user, eligible], axis=0)
        mean = np.mean(ranks[:, user, eligible], axis=0)
        order = np.lexsort((items[eligible], mean, median))
        chosen = items[eligible[order[:k]]]
        top[user, :len(chosen)] = chosen
    return top


def _average_ascending(values):
    """Average zero-based ranks, with smaller values ranked first."""
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    edges = np.r_[0, np.flatnonzero(np.diff(ordered) != 0) + 1, len(values)]
    result = np.empty(len(values), dtype=float)
    for start, stop in zip(edges[:-1], edges[1:]):
        result[order[start:stop]] = (start + stop - 1) / 2
    return result


def aligned_top(v, scores, mask=None, k=20):
    """Apply the frozen aligned ranking, optionally on each user's eligible set.

    With the full pool this delegates to ``Validation.rank`` exactly. Under a
    mask, score and G ranks are rebuilt after filtering, then the frozen
    median/mean fusion and same-Q priority rule are applied to eligible items.
    """
    values = _scores3(scores)
    n_seeds, n_users, n_items = values.shape
    items = _pool(v.pool, n_items)
    excluded = _mask(mask, n_users, n_items)
    k = _k(k)
    if n_users != len(v.uids):
        raise ValueError("scores user axis must match Validation.uids")

    # Validation.rank is the reference implementation for the all-pool case.
    if not excluded.any():
        if not np.array_equal(items, np.asarray(v.pool)):
            raise ValueError("pool must exactly match Validation.pool")
        return np.asarray(v.rank(values))[:, :k].copy()

    g_rank = np.asarray(v.g_rank)
    classes = np.asarray(v.classes)
    priority = np.asarray(v.priority)
    if g_rank.shape not in ((n_items,), (n_users, n_items)) or classes.shape != (n_items,):
        raise ValueError("Validation G ranks and Q classes must match the pool")
    if priority.shape != (n_users, n_items):
        raise ValueError("Validation same-Q priorities must have shape [users, items]")

    top = np.full((n_users, _TOP_LIMIT), _PAD, dtype=items.dtype)
    for user in range(n_users):
        eligible = np.flatnonzero(~excluded[user])
        if not len(eligible):
            continue
        eligible_ids = items[eligible]
        score_ranks = np.empty((n_seeds, len(eligible)), dtype=np.int32)
        for seed in range(n_seeds):
            order = np.lexsort((eligible_ids, -values[seed, user, eligible]))
            score_ranks[seed, order] = np.arange(len(eligible), dtype=np.int32)

        # v.g_rank is already a zero-based descending rank over the full pool.
        # Re-rank its restricted values so masked items do not affect G's scale.
        user_g = g_rank if g_rank.ndim == 1 else g_rank[user]
        restricted_g = _average_ascending(user_g[eligible])
        per_seed = np.empty_like(score_ranks)
        for seed in range(n_seeds):
            coarse = np.lexsort((eligible_ids, score_ranks[seed],
                                 score_ranks[seed] + restricted_g))
            per_seed[seed, coarse] = np.arange(len(eligible), dtype=np.int32)

        medians = np.median(per_seed, axis=0)
        means = np.mean(per_seed, axis=0)
        base_order = np.lexsort((eligible_ids, means, medians))
        limit = min(_TOP_LIMIT, len(eligible))
        strict_rank = np.empty(len(eligible), dtype=np.int32)
        strict_rank[base_order] = np.arange(len(eligible), dtype=np.int32)

        # Priority can only reorder same-Q items that remain eligible.
        class_members = {}
        eligible_classes = classes[eligible]
        for q_class in np.unique(eligible_classes[base_order[:limit]]):
            group = np.flatnonzero(eligible_classes == q_class)
            group_order = np.lexsort((eligible_ids[group], strict_rank[group],
                                      -priority[user, eligible[group]]))
            class_members[q_class] = iter(group[group_order].tolist())

        selected = []
        for candidate in base_order[:limit]:
            q_class = eligible_classes[candidate]
            selected.append(eligible_ids[next(class_members[q_class])])
        top[user, :limit] = selected
    return top[:, :k].copy()


def interaction(top, pool, target):
    """Compute macro Recall@20 and binary NDCG@20 on validation interactions."""
    picks = np.asarray(top)
    labels = np.asarray(target, dtype=bool)
    if picks.ndim == 1:
        picks = picks[None, :]
    if labels.ndim == 1:
        labels = labels[None, :]
    if picks.ndim != 2 or labels.ndim != 2 or picks.shape[0] != labels.shape[0]:
        raise ValueError("top and target must have matching [users, ...] axes")
    items = _pool(pool, labels.shape[1])

    lookup = {int(item): col for col, item in enumerate(items)}
    width = min(_TOP_LIMIT, picks.shape[1])
    hits = np.zeros((len(picks), width), dtype=bool)
    for user, row in enumerate(picks[:, :width]):
        selected = [int(item) for item in row if int(item) != _PAD]
        if len(set(selected)) != len(selected):
            raise ValueError("top contains duplicate item IDs")
        for position, item in enumerate(row):
            item = int(item)
            if item == _PAD:
                continue
            if item not in lookup:
                raise ValueError(f"top contains item {item} outside pool")
            hits[user, position] = labels[user, lookup[item]]

    relevant = labels.sum(axis=1)
    effective = relevant > 0
    n_effective = int(effective.sum())
    if not n_effective:
        return {"recall20": None, "ndcg20": None, "effective_users": 0}

    recall = hits.sum(axis=1)[effective] / relevant[effective]
    discount = 1 / np.log2(np.arange(2, width + 2, dtype=float))
    dcg = (hits[effective] * discount).sum(axis=1)
    ideal_width = np.minimum(relevant[effective], _TOP_LIMIT).astype(int)
    ideal_discount = 1 / np.log2(np.arange(2, _TOP_LIMIT + 2, dtype=float))
    ideal = np.asarray([ideal_discount[:count].sum() for count in ideal_width])
    return {"recall20": float(recall.mean()),
            "ndcg20": float((dcg / ideal).mean()),
            "effective_users": n_effective}
