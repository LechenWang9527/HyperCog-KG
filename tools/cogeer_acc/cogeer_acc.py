"""CogEER equations (29)-(33), implemented from the supplied PDF."""
import numpy as np


def history_stats(tags, responses, uids, user_count):
    tags = np.asarray(tags)
    y = np.asarray(responses)
    u = np.asarray(uids)
    assert tags.ndim == 2 and len(tags) == len(y) == len(u)
    assert np.all((tags == 0) | (tags == 1)) and np.all((y == 0) | (y == 1))
    n = np.zeros((user_count, tags.shape[1]), dtype=np.float64)
    s = np.zeros_like(n)
    np.add.at(n, (u, tags), 1)
    np.add.at(s, (u, tags), tags * y[:, None])
    return n, s, float(y.mean())


def item_fit(h_k, df_k, mastery, clip_components=False):
    h = np.asarray(h_k, dtype=float)
    df = np.asarray(df_k, dtype=float)
    m = np.asarray(mastery, dtype=float)
    if len(h) > 0 and not (len(h) == len(df) == len(m)):
        raise ValueError("invalid KC set")
    if not (
        np.isfinite(h).all()
        and np.isfinite(df).all()
        and np.isfinite(m).all()
    ):
        raise ValueError("nonfinite")
    if np.any((m < 0) | (m > 1)):
        raise ValueError("mastery outside [0,1]")
    if clip_components:
        h = np.clip(h, 0.05, 0.95)
        df = np.clip(df, 0.05, 0.95)
    h_e = np.clip(h.mean(), 0.05, 0.95)
    df_e = np.clip(df.mean(), 0.05, 0.95)
    diff = 1 - df_e
    p = (h_e * (1 - diff)) / (
        h_e * (1 - diff) + (1 - h_e) * diff
    )
    if np.any(m == 0):
        d = 0.0
    else:
        d = float(np.exp(np.log(m).mean()))
    return float(p), d, float(1 - abs(p - d))


def evaluate(
    q, n, s, global_mean, mastery, rankings, k,
    clip_components=False, df_k=None
):
    q = np.asarray(q)
    n = np.asarray(n)
    s = np.asarray(s)
    mastery = np.asarray(mastery)
    rankings = np.asarray(rankings)
    if (
        rankings.ndim != 2
        or rankings.shape[1] < k
        or len(rankings) != len(n)
    ):
        raise ValueError("rank shape")
    if np.any(rankings[:, :k] < 0) or np.any(rankings[:, :k] >= len(q)):
        raise ValueError("bad exercise id")
    if np.any(q.sum(axis=1) == 0):
        raise ValueError("Q contains empty exercise; formula undefined")
    if df_k is None:
        global_n = n.sum(0)
        global_s = s.sum(0)
        if np.any(global_n == 0):
            raise ValueError("unobserved KC, df_k not defined by paper")
        df = global_s / global_n
    else:
        df = np.asarray(df_k, dtype=float)
        if df.shape != (q.shape[1],) or not np.isfinite(df).all():
            raise ValueError("bad global KC correctness")
    result = np.zeros(len(n))
    for u in range(len(n)):
        scores = []
        for e in rankings[u, :k]:
            kc = np.flatnonzero(q[e])
            h = np.divide(
                s[u, kc],
                n[u, kc],
                out=np.full(len(kc), global_mean, dtype=float),
                where=n[u, kc] > 0,
            )
            scores.append(
                item_fit(h, df[kc], mastery[u, kc], clip_components)[2]
            )
        result[u] = np.mean(scores)
    return result