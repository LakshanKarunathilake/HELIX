"""Text for the sentence ranker (eval/revision/PROTOCOL-2.md, method S). Answers are written for the training split only.

  python -m eval.trained.prepare   # -> round2/data/{train,dev,test}.jsonl, concepts.jsonl
"""
import csv
import json
import re
import time
from collections import defaultdict
from eval.revision import core, llm_snapshots as ls
from eval.debate.snapshot import concept_texts, definitions, semantic_types
from eval.run_hint_analysis import load_doc_texts
t0 = time.time()
log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
K = 30
OUT = core.OUT / 'round2/data'
norm = lambda s: ' '.join(re.sub('[^0-9a-z]+', ' ', s.lower()).split())
R = {(d, s): ls.ordered(core.load(d, s)) for d in core.DATASETS for s in core.SPLITS}
TOP = {(k, r['id']): core.top(r, K) for k, rows in R.items() for r in rows}
umls = {c for (k, _), v in TOP.items() if k[0] == 'medmentions' for c, _ in v}
mesh_ids = {c for (k, _), v in TOP.items() if k[0] != 'medmentions' for c, _ in v}
mesh = {p for c in mesh_ids for p in core.id_parts(c)}
OUT.mkdir(parents=True, exist_ok=True)
log(len(umls), 'CUIs', len(mesh), 'MeSH/OMIM codes')
kbs = {d: core.load_kb(d) for d in core.DATASETS}
lookup = concept_texts(core.META / 'MRCONSO.RRF', umls, mesh)
cu = {c for d in core.DATASETS for i in (umls if d == 'medmentions' else mesh_ids) for c in kbs[d]['cuis'].get(i, ())}
defs = definitions(core.META / 'MRDEF.RRF', cu)
tn, ct = semantic_types(core.META / 'MRSTY.RRF')
log('texts read')
names = defaultdict(set)
csv.field_size_limit(10 ** 9)
with open(core.MAIN / 'eval/out/umls_full.dict.csv', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        if row['CUI'] in umls:
            names[row['CUI']] = {norm(x) for x in row['Terms'].split('||')} - {''}
code = defaultdict(set)
for c in mesh_ids:
    for p in core.id_parts(c):
        code[p].add(c)
with open(core.META / 'MRCONSO.RRF', encoding='utf-8') as f:
    for line in f:
        if '|MSH|' in line or '|OMIM|' in line:
            x = line.split('|')
            if x[11] in ('MSH', 'OMIM') and x[13] in code:
                for c in code[x[13]]:
                    names[c].add(norm(x[14]))
log('names for', sum((bool(names[c]) for c in umls | mesh_ids)), 'of', len(umls | mesh_ids))
make = {d: ls.concept_maker(lookup, defs, tn, ct, kbs[d]['cuis']) for d in core.DATASETS}
with open(OUT / 'concepts.jsonl', 'w') as f:
    for ids, d in ((umls, 'medmentions'), (mesh_ids, 'bc5cdr-dis')):
        for c in sorted(ids):
            r = make[d](c)
            rec = {'id': c, 'name': r['label'], 'types': r['types'], 'aliases': r['aliases'][:5], 'def': r['definition'][:220]}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
tri = lambda s: {f'  {s} '[i:i + 3] for i in range(len(s) + 2)}
ntri, cache = ({}, {})

def closest(q, c):
    if (q, c) not in cache:
        a = tri(q)
        b = (-1.0, '')
        for n in sorted(names.get(c, ())):
            if n not in ntri:
                ntri[n] = tri(n)
            s = 2 * len(a & ntri[n]) / (len(a) + len(ntri[n]))
            b = max(b, (s, n), key=lambda x: x[0])
        cache[q, c] = b[1]
    return cache[q, c]
for split in core.SPLITS:
    out, bad, nogold = (open(OUT / f'{split}.jsonl', 'w'), 0, 0)
    for d in core.DATASETS:
        with ls.in_main():
            texts = load_doc_texts(d, ls.PUBTATOR)
        for r in R[d, split]:
            t = texts[r['doc']]
            a, b = (int(x) for x in r['span'].split('-')[:2])
            bad += norm(t[a:b]) != norm(r['text'])
            q = norm(r['query'])
            cs = TOP[(d, split), r['id']]
            rec = {'id': r['id'], 'ds': d, 'doc': r['doc'],
                   'l': t[max(0, a - 400):a], 'm': r['text'], 'r': t[b:b + 400],            # text left of, at and right of the mention
                   'long': r['query'] if norm(r['query']) != norm(r['text']) else '',
                   'type': tn.get(r['type'], r['type']), 'c': [[c, closest(q, c)] for c, _ in cs]}
            if split == 'train':
                rec['y'] = [i for i, (c, _) in enumerate(cs) if core.correct(c, r['gold'])]
                nogold += not rec['y']
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
    out.close()
    ntri.clear()
    cache.clear()
    log(split, 'text at the span differs from the mention:', bad, '| train mentions without the concept in the list:', nogold)
