"""Combining the tree re-ranker (T), the sentence ranker (S) and the language model: choose on dev, then score test once
(eval/revision/PROTOCOL-2.md).

  python -m eval.trained.choose first               # the ranker chosen with the saved model answers -> round2/first.json
  python -m eval.trained.choose lists --split dev   # snapshots of that ranker's first ten where it is unsure (no answers inside)
  python -m eval.trained.choose select              # the final choice -> round2/selected.json, dev.json
  python -m eval.trained.choose test                # -> round2/test.json

Every result file is written once. Reads round2/tree.*.pkl (eval.trained.tree), round2/runs/*/*.scores.jsonl
(eval.trained.ranker), the model answers of eval.revision.runner.single and the choice of eval.revision.scenarios.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from eval.revision import core, scenarios as sc
O = core.OUT / 'round2'
DS = core.DATASETS
BASES = ('biomedbert', 'biolinkbert')
TS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
AS = tuple((round(i / 10, 1) for i in range(11)))
SIMPLE = ('T', 'S', 'T+S')
RUN = {'dev': 'A', 'test': 'B'}


def soft(v):
    v = np.array(v, float)
    v = np.exp(v - v.max())
    return v / v.sum()


class Data:
    """One split: the lists, the rankers' scores and the model's answers."""

    def __init__(s, split, folder=O):
        s.split, s.folder = (split, folder)
        s.rows = {d: core.load(d, split) for d in DS}
        s.top = {r['id']: core.top(r, 30) for d in DS for r in s.rows[d]}
        s.tree = {}
        for d in DS:
            s.tree.update(pickle.load(open(folder / f'tree.{d}.{split}.pkl', 'rb')))
        s.sent = {}
        for b in BASES:
            p = folder / f'runs/{b}/{split}.scores.jsonl'
            if p.exists():
                s.sent[b] = {x['id']: x['s'] for x in map(json.loads, open(p))}
        s.llm = {d: sc.read_run(core.OUT / f'llm/runs/{RUN[split]}/{d}.{split}') for d in DS}
        s.llm2 = {}

    def probs(s, i, kind, base, a):
        c = [x for x, _ in s.top[i]]
        t = np.array([s.tree[i][x] for x in c]) + 1e-09
        lt = np.log(t / t.sum())
        if kind == 'T':                      # the classifier's own probabilities
            return (c, t)
        q = np.log(soft(s.sent[base][i]) + 1e-09)
        return (c, soft(q) if kind == 'S' else soft(a * q + (1 - a) * lt))

    def ranked(s, kind, base, a):
        """{mention: (first choice, margin, first ten)}"""
        out = {}
        for i in s.top:
            c, p = s.probs(i, kind, base, a)
            o = np.argsort(-p, kind='stable')
            out[i] = (c[o[0]], float(p[o[0]] - (p[o[1]] if len(o) > 1 else 0)), [c[j] for j in o[:10]])
        return out


def run_method(D, rk, t, lists, nil):
    """Picks and the distinct requests of one method, per corpus."""
    picks, req = ({}, {})
    for d in DS:
        src = D.llm[d] if lists == 'retrieval' else D.llm2.get(d)
        keys = set()
        for r in D.rows[d]:
            i = r['id']
            own, m, _ = rk[i]
            picks[i] = own
            if t and m < t:
                a = src['answer'].get(i)
                keys.add(src['key'].get(i, 'missing:' + i))
                picks[i] = own if a == core.NIL and nil == 'replaced' else a
        req[d] = len(keys)
    return (picks, req)


def value(D, d, picks):
    return np.array([float(core.correct(picks[r['id']], r['gold'])) for r in D.rows[d]])


def methods(bases):
    yield ('T', None, 0.0)
    for b in bases:
        yield ('S', b, 1.0)
        for a in AS[1:-1]:
            yield ('T+S', b, a)


def grid(D, lists=('retrieval',)):
    out = []
    for kind, b, a in methods(D.sent):
        rk = D.ranked(kind, b, a)
        for t, l, n in itertools.product(TS, lists, ('replaced', 'kept')):
            if t == 0 and (l != 'retrieval' or n != 'replaced') or (l == 'ranker' and (not D.llm2)):
                continue
            if l == 'ranker' and (kind, b, a) != D.llm2_for:
                continue
            p, q = run_method(D, rk, t, l, n)
            acc = {d: 100 * value(D, d, p).mean() for d in DS}
            out.append({'ranker': kind, 'base': b, 'a': a, 't': t, 'lists': l, 'nil': n, 'acc': acc,
                        'mean': float(np.mean(list(acc.values()))), 'requests': sum(q.values()), 'req': q})
    return out


def choose(g, within=0.1):
    """The setting with the fewest requests within 0.10 points of the best mean, then the simpler one."""
    b = max((x['mean'] for x in g))
    near = [x for x in g if x['mean'] >= b - within - 1e-09]
    order = lambda x: (x['requests'], SIMPLE.index(x['ranker']), x['lists'] == 'ranker', x['nil'] == 'kept',
                       -x['mean'], x['base'] or '', x['a'])
    return (min(near, key=order), b, len(near))


def once(p, x):
    if p.exists():
        raise SystemExit(f'{p} exists; it is written once')
    p.write_text(json.dumps(x, indent=1, default=float))


def best_round1(d, split):
    sel = json.load(open(core.OUT / 'results/scenarios.selected.json'))['best'][d]
    S = sc.prepare(d, split, core.OUT / f'llm/runs/{RUN[split]}', core.OUT / 'results')
    return dict(zip(S.ids, S.values(sel['T'], sel['P'], sel['N'])))


def digest(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=float).encode()).hexdigest()


def make_lists(split, kind, base, a, limit=0.5):
    """Snapshots with the ranker's first ten, in its order, for mentions with a margin below the limit. No answers inside."""
    from eval.debate.snapshot import concept_texts, definitions, semantic_types
    from eval.run_hint_analysis import load_doc_texts
    from eval.revision import llm_snapshots as ls
    D = Data(split)
    rk = D.ranked(kind, base, a)
    keep = {i for i, (_, m, _) in rk.items() if m < limit}
    out = O / 'snapshots'
    n = {}
    ids = {d: {c for r in D.rows[d] if r['id'] in keep for c in rk[r['id']][2]} for d in DS}
    mesh = {p for d in DS[1:] for c in ids[d] for p in core.id_parts(c)}
    kbs = {d: core.load_kb(d) for d in DS}
    look = concept_texts(core.META / 'MRCONSO.RRF', ids['medmentions'], mesh)
    defs = definitions(core.META / 'MRDEF.RRF', {c for d in DS for i in ids[d] for c in kbs[d]['cuis'].get(i, ())})
    tn, ct = semantic_types(core.META / 'MRSTY.RRF')
    for d in DS:
        with ls.in_main():
            texts = load_doc_texts(d, ls.PUBTATOR)
        con = ls.concept_maker(look, defs, tn, ct, kbs[d]['cuis'])
        rec = []
        for r in ls.ordered(D.rows[d]):
            if r['id'] in keep:
                m = ls.mention_record(d, r, texts[r['doc']], tn.get(r['type'], r['type']), con)
                s = dict(D.top[r['id']])
                m['cands'] = [{**con(c), 'score': float(s[c])} for c in rk[r['id']][2]]
                rec.append(m)
        ls.write(out / f'{d}.{split}', rec, {'track': d, 'split': split, 'mentions': len(rec), 'relations': 'none',
                                             'candidates': f'the first ten of the ranker {kind} {base} {a}'})
        n[d] = len(rec)
    return n


def report(D, c):
    """The chosen method and its parts on one split, with intervals, against round 1."""
    full = (c['ranker'], c['base'], c['a'])
    kinds = {full, ('T', None, 0.0), ('S', c['base'] or next(iter(D.sent), None), 1.0)}
    rk = {k: D.ranked(*k) for k in kinds if k[0] == 'T' or k[1]}
    alone = lambda k: run_method(D, rk[k], 0.0, 'retrieval', 'replaced')
    M = {'chosen method': run_method(D, rk[full], c['t'], c['lists'], c['nil']), 'chosen ranker alone': alone(full)}
    for k in rk:
        M[{'T': 'tree re-ranker alone', 'S': 'sentence ranker alone', 'T+S': 'blend alone'}[k[0]]] = alone(k)
    out = {'corpora': {}, 'family_c': {}}
    for d in DS:
        rows = D.rows[d]
        ids = [r['id'] for r in rows]
        train = core.load(d, 'train')
        cs = set().union(*(r['gold'] | r['gold_old'] for r in train))
        ws = {sc.norm(r['text']) for r in train}
        old = best_round1(d, D.split)
        n_all = len(set(D.llm[d]['key'].values()))
        V = {'search': {r['id']: core.expected_hit(r, 1) for r in rows}, 'best without training (round 1)': old}
        V |= {k: dict(zip(ids, value(D, d, p))) for k, (p, _) in M.items()}
        seen = {r['id']: bool((r['gold'] | r['gold_old']) & cs) for r in rows}
        known = {r['id']: sc.norm(r['text']) in ws for r in rows}
        mean = lambda v: 100 * float(np.mean(list(v)))
        sub = lambda v, f, w: {'n': sum(f[i] == w for i in ids), 'acc': mean(v[i] for i in ids if f[i] == w)}
        out['corpora'][d] = {
            'n': len(rows), 'documents': len({r['doc'] for r in rows}), 'requests_all': n_all,
            'ceiling10': mean(core.expected_hit(r, 10) for r in rows),
            'ceiling30': mean(core.expected_hit(r, 30) for r in rows),
            'rows': {k: {'acc': mean(v.values()), 'ci95': list(core.interval(core.by_doc(rows, v))),
                         'concept_seen': sub(v, seen, True), 'concept_new': sub(v, seen, False),
                         'wording_seen': sub(v, known, True), 'wording_new': sub(v, known, False)}
                     for k, v in V.items()}}
        for k, (_, q) in M.items():
            out['corpora'][d]['rows'][k]['requests'] = q[d]
        out['family_c'][d] = core.compare_values(rows, V['chosen method'], old)
        gain = core.compare_values(rows, V['chosen method'], V['chosen ranker alone'])
        out['corpora'][d]['chosen_minus_ranker'] = {k: v for k, v in gain.items() if k != 'p'}
    h = core.holm({d: v['p'] for d, v in out['family_c'].items()})
    for d, v in out['family_c'].items():
        v['p_holm'] = h[d]
    return out


def show(o):
    for d, c in o['corpora'].items():
        print(f"\n{d}: n {c['n']}, all requests {c['requests_all']}, "
              f"right concept in the first 10/30: {c['ceiling10']:.2f}/{c['ceiling30']:.2f}")
        for k, m in c['rows'].items():
            pair = lambda what: f"{m[what + '_seen']['acc']:.1f}/{m[what + '_new']['acc']:.1f}"
            print(f"  {k:34} {m['acc']:6.2f} [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}] seen/new concept {pair('concept')} "
                  f"seen/new wording {pair('wording')} requests {m.get('requests', '')}")
        f = o['family_c'][d]
        print(f"  against round 1: {f['difference']:+.2f} [{f['ci95'][0]:+.2f}, {f['ci95'][1]:+.2f}] "
              f"p {f['p']:.2g} Holm {f['p_holm']:.2g}")


def use_lists(D, c):
    p = O / f'llm/{D.split}'
    if p.exists() and c:
        D.llm2 = {d: sc.read_run(p / f'{d}.{D.split}') for d in DS}
        D.llm2_for = (c['ranker'], c['base'], c['a'])


def main():
    cmd = sys.argv[1]
    arg = lambda n, default=None: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else default
    if cmd == 'first':
        D = Data('dev')
        assert len(D.sent) == 2
        g = grid(D)
        c, b, n = choose(g)
        once(O / 'first.json', {'chosen': c, 'best_mean': b, 'within': n, 'grid': g})
        print(json.dumps(c, indent=1), b, n)
    elif cmd == 'lists':
        c = json.load(open(O / 'first.json'))['chosen']
        print(make_lists(arg('--split'), c['ranker'], c['base'], c['a']))
    elif cmd == 'select':
        D = Data('dev')
        c1 = json.load(open(O / 'first.json'))['chosen']
        use_lists(D, c1)
        g = grid(D, ('retrieval', 'ranker'))
        c, b, n = choose(g)
        files = sorted([*O.glob('tree.*.pkl'), *O.glob('runs/*/*.scores.jsonl'), *O.glob('llm/dev/*/decisions.jsonl')])
        body = {'split': 'dev', 'chosen': c, 'best_mean': b, 'within': n, 'grid': g,
                'protocol': sc.sha256(Path(core.__file__).with_name('PROTOCOL-2.md')),
                'inputs': {str(p.relative_to(O)): sc.sha256(p) for p in files}}
        once(O / 'selected.json', {**body, 'checksum': digest(body)})
        print(json.dumps(c, indent=1), b, n)
        r = report(D, c)
        once(O / 'dev.json', r)
        show(r)
    elif cmd == 'test':
        s = json.load(open(O / 'selected.json'))
        assert digest({k: v for k, v in s.items() if k != 'checksum'}) == s['checksum'], 'the choice was changed'
        assert all((sc.sha256(O / p) == h for p, h in s['inputs'].items())), 'an input changed after the choice'
        D = Data('test')
        use_lists(D, json.load(open(O / 'first.json'))['chosen'])
        r = report(D, s['chosen'])
        once(O / 'test.json', {**r, 'chosen': s['chosen'], 'selection': s['checksum']})
        show(r)

if __name__ == '__main__':
    main()
