"""Run the single frozen held-out comparison. No fitting or model selection."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .data import GRAPH, ROOT, ROSTER, RUN, SEM, SOURCE, dictionary, history, mixed_rows, model_arrays
from .evaluate import METRICS, PREFIX, Validation, average_ranks
from .verify import sha

OUT = ROOT / 'runs/embedding_upgrade_test_20261124'
CONFIG = SEM / 'selected_configuration.json'
CACHE = SEM / 'stability/test/results.npz'
REFERENCE = ROOT / 'runs/po_seen_comparison_20261103/reference.npz'
TRAIN_SOURCE = SOURCE / 'original_steps.npz'
EXPANDED_PREFIX = SOURCE / 'prefix_sequences.npz'
LEGACY_HASHES = RUN / 'artifact_hashes.json'
SEEDS = (42, 43, 44)
ARMS = ('frozen', 'uniform', 'aligned')
BOOTSTRAP_SEED = 20261124
BOOTSTRAPS = 10000


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def checked_sha(path, expected):
    value = sha(path)
    if value != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return value


def verify_inputs():
    legacy = read_json(LEGACY_HASHES)['files']
    for path, expected in legacy.items():
        checked_sha(ROOT / path, expected)
    config = read_json(CONFIG)
    sources = config['fixed_recommendation_inputs']
    fields = [config['selected_P']] + [sources[name] for name in ('M', 'EFR', 'Q', 'content_weights')]
    frozen = {s['path']: checked_sha(ROOT / s['path'], s['sha256']) for s in fields}
    for name, kind in (('entities.dict', 'entity'), ('relations.dict', 'relation')):
        name_path = GRAPH / name
        frozen[name_path.relative_to(ROOT).as_posix()] = checked_sha(
            name_path, sources[f'D_{kind}_dictionary']['sha256'])
    for seed, info in zip(SEEDS, config['control_full_KGE_runs']['runs']):
        if int(info['seed']) != seed:
            raise ValueError('Frozen seed order mismatch')
        for key in ('entity_embedding', 'relation_embedding'):
            p = f'{info["directory"]}/{key}.npy'
            frozen[p] = checked_sha(ROOT / p, info[key + '_sha256'])
    p = GRAPH / 'triples.txt'
    frozen[p.relative_to(ROOT).as_posix()] = checked_sha(
        p, read_json(RUN / 'verification.json')['train_graph_sha256'])
    for p in (CONFIG, CACHE, REFERENCE, ROSTER, TRAIN_SOURCE, EXPANDED_PREFIX, LEGACY_HASHES):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    return frozen, len(legacy)


def check_split(split):
    groups = [split[key] for key in ('train', 'valid', 'test')]
    for xs, count in zip(groups, (367, 92, 115)):
        if len(xs) != count or len(set(xs)) != count:
            raise ValueError('Unexpected split length or repeated student')
    if set().union(*groups) != set(range(574)):
        raise ValueError('Split overlaps or does not cover the expected student universe')
    return groups


def prefix_audit(uids, q, efr):
    """Verify the original cutoff, expanded step identities and EFR from test prefixes."""
    positions = sorted({p for u in uids for p in (int(u), int(u) + 1)})
    original = dict(zip(positions, mixed_rows(TRAIN_SOURCE, positions, 'offsets')))
    expanded = dict(zip(positions, mixed_rows(EXPANDED_PREFIX, positions, 'offsets')))
    cuts = mixed_rows(TRAIN_SOURCE, uids, 'cut_steps')
    lengths = np.asarray([original[u + 1] - original[u] for u in uids])
    np.testing.assert_array_equal(cuts, np.floor(.8 * lengths))
    orig_rows = [i for u, cut in zip(uids, cuts) for i in range(original[u], original[u] + cut)]
    exp_rows = [i for u in uids for i in range(expanded[u], expanded[u + 1])]
    expected = mixed_rows(TRAIN_SOURCE, orig_rows, 'source_rows')
    raw = mixed_rows(EXPANDED_PREFIX, exp_rows, 'source_rows')
    concept = mixed_rows(EXPANDED_PREFIX, exp_rows, 'concepts')
    times = mixed_rows(EXPANDED_PREFIX, exp_rows, 'timestamps')
    starts = np.r_[0, np.cumsum([expanded[u + 1] - expanded[u] for u in uids])]
    rounded_ties = 0
    q_int = q.astype(np.int32)
    q_count = q_int.sum(1)
    for row, (begin, end) in enumerate(zip(starts, starts[1:])):
        steps = raw[begin:end]
        selected = steps[np.r_[True, steps[1:] != steps[:-1]]]
        stop = int(cuts[:row].sum())
        np.testing.assert_array_equal(selected, expected[stop:stop + cuts[row]])
        state = np.ones(112)
        last, written = {}, {}
        for k, t in zip(concept[begin:end], times[begin:end]):
            k, t = int(k), int(t)
            if k not in written or written[k] < t:
                gap = round((t - last[k]) / 600000., 3) if k in last else 0.
                state[k] = round(1 - np.exp(-gap), 2)
                written[k] = t
            last[k] = t
        # Work in integer hundredths. At an exact half cent, exporter BLAS
        # accumulation can round to either nearest cent. Preserve its stored EFR.
        total = q_int @ np.rint(state * 100).astype(np.int32)
        efr_cents = np.rint(efr[row] * 100).astype(np.int32)
        error_twice = 2 * np.abs(total - efr_cents * q_count)
        if np.any(error_twice > q_count):
            raise ValueError('Frozen EFR disagrees with prefix-derived KC states')
        reconstructed = np.asarray([round(float(x), 2) for x in (q @ state) / q_count],
                                   np.float32)
        different = reconstructed != efr[row]
        if np.any(different & (error_twice != q_count)):
            raise ValueError('Frozen EFR disagrees outside exact rounding ties')
        rounded_ties += int(different.sum())
    return {'test_students': len(uids), 'original_prefix_steps': len(orig_rows),
            'expanded_prefix_events': len(exp_rows), 'cut_rule_verified': True,
            'expanded_source_rows_equal': True, 'efr_exact_cent_rule_verified': True,
            'efr_float_rounding_ties': rounded_ties}


def exact_report(computed, archived):
    count = int(np.count_nonzero(computed != archived))
    return {'count': int(computed.size), 'unequal': count,
            'max_abs_error': float(np.max(np.abs(computed - archived)))}


class HeldOut(Validation):
    def __init__(self, train, test):
        self.uids = np.asarray(test)
        with np.load(CACHE, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['uids'], self.uids)
            self.pool = z['pool']
            self.g_rank = average_ranks(np.round(z['G_content'], 12))
            self.priority = z['sameq_priority']
            self.classes = z['Q_class']
            self.old_scores = z['control_P_L1_scores']
            self.old_top = z[PREFIX + '_Top20']
            self.old_stats = np.stack([z[PREFIX + '_' + m] for m in METRICS], axis=1)
            idx = z['rpa_reference_indices']
        with np.load(REFERENCE, allow_pickle=False) as z:
            np.testing.assert_array_equal(self.pool, np.flatnonzero(z['support']))
        if len(self.pool) != 729 or self.old_scores.shape != (3, 115, 729):
            raise ValueError('Unexpected frozen cache dimensions')
        np.testing.assert_array_equal(mixed_rows(REFERENCE, idx, 'uids'), self.uids)
        self.j = mixed_rows(REFERENCE, idx, 'J_seen')
        self.m = mixed_rows(SOURCE / 'baseline_rasch/vectors.npy', self.uids)
        self.p = mixed_rows(SEM / 'vectors/control.npy', self.uids)
        efr = mixed_rows(SOURCE / 'forgetting_prefix.npz', self.uids, 'EFR')
        self.q = np.loadtxt(ROOT / 'data/processed/kg4ex_algebra/Q.csv', delimiter=',', dtype=np.uint8)
        _, classes = np.unique(self.q[self.pool], axis=0, return_inverse=True)
        np.testing.assert_array_equal(classes, self.classes)
        self.prefix = prefix_audit(self.uids, self.q, efr)
        self.n, self.s, self.mean, self.df = history(train, test)
        eid, rid = dictionary('entities.dict'), dictionary('relations.dict')
        self.items = np.array([eid[f'ex{i}'] for i in self.pool])
        self.kc = np.array([eid[f'kc{k}'] for k in range(112)])
        self.rec = rid['rec']

        def rows(prefix, mat):
            return np.array([[rid[f'{prefix}{round(float(v), 2)}'] for v in row] for row in mat])

        self.ml_id = rows('mlkc', self.m)
        self.pk_id = rows('pkc', self.p)
        self.fr_id = rows('exfr', efr[:, self.pool])
        self.draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, len(test), size=(BOOTSTRAPS, len(test)))


def mean(values):
    return dict(zip(METRICS, values.mean(axis=0).tolist()))


def evaluate_subset(v, scores, indices):
    metrics, tops = {}, {}
    for arm, array in scores.items():
        top = v.rank(array[indices])
        if any(len(set(row)) != 20 for row in top):
            raise ValueError(f'{arm}: repeated item in Top20')
        tops[arm] = top
        metrics[arm] = v.metric(top)
    report = {'means': {arm: mean(vals) for arm, vals in metrics.items()},
              'aligned_minus_frozen': v.compare(metrics['aligned'], metrics['frozen']),
              'aligned_minus_uniform': v.compare(metrics['aligned'], metrics['uniform'])}
    return report, tops, metrics


def score_seed(v, rows, index, arm, seed):
    if arm == 'frozen':
        e, r = model_arrays(seed, rows)
    else:
        with np.load(RUN / arm / f'seed{seed}/embeddings.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['entity_ids'], rows)
            e, r = z['entity'], z['relation']
    if e.shape != (len(rows), 1000) or r.shape != (304, 1000):
        raise ValueError(f'Unexpected sealed weight shape for {arm} seed {seed}')
    scores, seconds = v.scores(e, r, index)
    print(f'{arm} seed{seed} scored in {seconds:.1f}s', flush=True)
    return scores, seconds


def reserve_once(path):
    dump(path, {'started_utc': datetime.now(timezone.utc).isoformat(),
                'arms': ['uniform', 'aligned'], 'seeds': list(SEEDS)})


def main():
    lock = OUT / 'evaluation_started.json'
    if lock.exists():
        raise FileExistsError('Held-out candidate scoring has already been started')
    frozen, historical_count = verify_inputs()
    train, valid, test = check_split(read_json(ROSTER))
    protocol = {'arms': list(ARMS), 'seeds': list(SEEDS), 'runtime': read_json(OUT/'runtime.json'),
                'rules': 'fixed L1 + test G_content, complete median rank fusion, then same-Q rerank',
                'bootstrap_resamples': BOOTSTRAPS, 'bootstrap_seed': BOOTSTRAP_SEED,
                'training': 'none', 'tuning': 'none', 'candidate_scoring_attempts_allowed': 1,
                'input_hashes': frozen, 'codex15_verified_files': historical_count,
                'script_sha256': sha(Path(__file__)),
                'scoring_sha256': sha(ROOT/'tools/embedding_upgrade/evaluate.py')}
    dump(OUT / 'protocol.json', protocol)
    v = HeldOut(train, test)
    eid = dictionary('entities.dict')
    rows = np.array(sorted(i for name, i in eid.items() if not name.startswith('uid')))
    # All scorers only require KC and exercise rows. Sealed candidate arrays have
    # a train-only student block as well, which remains unused.
    train_entity_ids = {eid[f'uid{u}'] for u in train}
    rows = np.asarray(sorted(set(rows) | train_entity_ids))
    index = np.full(len(eid), -1)
    index[rows] = np.arange(len(rows))
    if np.any(index[[eid[f'uid{u}'] for u in valid + test]] >= 0):
        raise ValueError('A held-out student embedding was included')
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = list(workers.map(lambda s: score_seed(v, rows, index, 'frozen', s), SEEDS))
    baseline = np.stack([s for s, _ in first])
    top = v.rank(baseline)
    metrics = v.metric(top)
    checks = {'scores': exact_report(baseline, v.old_scores),
              'top20': exact_report(top, v.old_top),
              'per_student_metrics': {m: exact_report(metrics[:, i], v.old_stats[:, i])
                                      for i, m in enumerate(METRICS)},
              'prefix_and_isolation': {**v.prefix, 'fit_students': len(train),
                                       'valid_students': len(valid), 'pairwise_disjoint': True,
                                       'heldout_student_embedding_rows': 0}}
    dump(OUT / 'baseline_preflight.json', checks)
    np.testing.assert_array_equal(baseline, v.old_scores)
    np.testing.assert_array_equal(top, v.old_top)
    np.testing.assert_array_equal(metrics, v.old_stats)
    print('Frozen test baseline: all L1 scores, ranks and metrics reproduce exactly.', flush=True)
    reserve_once(lock)
    scores = {'frozen': baseline}
    seconds = {'frozen': [dt for _, dt in first]}
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = {(a, s): workers.submit(score_seed, v, rows, index, a, s)
                for a in ARMS[1:] for s in SEEDS}
        for name in ARMS[1:]:
            group = [jobs[name, s].result() for s in SEEDS]
            scores[name] = np.stack([s for s, _ in group])
            seconds[name] = [dt for _, dt in group]
    summary, tops, values = evaluate_subset(v, scores, list(range(3)))
    stored = {'uids': v.uids, 'pool': v.pool, 'bootstrap_draws': v.draws}
    for arm in ARMS:
        stored.update({f'{arm}_scores': scores[arm], f'{arm}_top20': tops[arm],
                       f'{arm}_metrics': values[arm]})
    summary['single_seed'] = {}
    summary['leave_one_out'] = {}
    for pos, seed in enumerate(SEEDS):
        for name, idx in (('single_seed', [pos]), ('leave_one_out', [j for j in range(3) if j != pos])):
            sub, sub_tops, sub_values = evaluate_subset(v, scores, idx)
            summary[name][str(seed)] = sub
            for arm in ARMS:
                stored[f'{name}_{seed}_{arm}_top20'] = sub_tops[arm]
                stored[f'{name}_{seed}_{arm}_metrics'] = sub_values[arm]
    summary['seconds_by_seed'] = seconds
    np.savez_compressed(OUT / 'test_results.npz', **stored)
    dump(OUT / 'summary.json', summary)
    print('One-shot evaluation saved.', flush=True)


if __name__ == '__main__':
    main()


