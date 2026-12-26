"""Sentence ranker (eval/revision/PROTOCOL-2.md, method S): a cross-encoder over the mention in its text and one candidate.
Needs a GPU, and only this file and the folder of eval.trained.prepare. Trains on train.jsonl, the only file with answers, then
scores the first 30 candidates of dev and test without knowing any answer there.

  python ranker.py train --data data --base microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --out runs/biomedbert
  python ranker.py score --data data --base ... --out runs/biomedbert --split dev        (then test)

``train`` continues from its last checkpoint. The second encoder of the comparison is michiyasunaga/BioLinkBERT-base, with
--out runs/biolinkbert. Copy <out>/<split>.scores.jsonl to eval/out/revision/round2/runs/<encoder>/ for eval.trained.choose.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

DATA = ''
SEED = 20261218
NEG = 7
MAXLEN = 224
EPOCHS = 3
GROUPS = 16
LR = 2e-05
t0 = time.time()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
read = lambda n: [json.loads(x) for x in open(f'{DATA}/{n}.jsonl', encoding='utf-8')]

class Ranker(torch.nn.Module):

    def __init__(s, base, size):
        super().__init__()
        s.enc = AutoModel.from_pretrained(base, add_pooling_layer=False).float()
        s.enc.resize_token_embeddings(size)
        s.drop = torch.nn.Dropout(0.1)
        s.out = torch.nn.Linear(s.enc.config.hidden_size, 1)

    def forward(s, **x):
        return s.out(s.drop(s.enc(**x).last_hidden_state[:, 0])).squeeze(-1)

class Text:
    """Mention side: the sentence with the mention marked. Candidate side: name, closest name, types, other names, definition."""

    def __init__(s, base):
        s.tok = AutoTokenizer.from_pretrained(base)
        s.tok.add_special_tokens({'additional_special_tokens': ['[M]', '[/M]']})
        s.con = {c['id']: c for c in read('concepts')}
        s.memo = {}
        s.cls, s.sep, s.pad = (s.tok.cls_token_id, s.tok.sep_token_id, s.tok.pad_token_id)
        s.ids = lambda x: s.tok(x, add_special_tokens=False, truncation=True, max_length=300)['input_ids']

    def left(s, r):
        m = s.ids('[M] ' + r['m'] + ' [/M]' + (' (' + r['long'] + ')' if r['long'] else ''))[:48]
        t = s.ids(r['type'])[:12]
        room = 128 - len(m) - len(t) - 1
        a, b = (s.ids(r['l']), s.ids(r['r']))
        na = min(len(a), max(room // 2, room - len(b)))
        nb = min(len(b), room - na)
        return (a[-na:] if na else []) + m + b[:nb] + [s.sep] + t

    def right(s, c, close):
        k = (c, close)
        if k not in s.memo:
            x = s.con[c]
            other = '; '.join((a for a in x['aliases'][:4]))
            s.memo[k] = s.ids(' | '.join((x['name'], close, x['types'], other, x['def'])))[:MAXLEN - 128 - 3]
            if len(s.memo) > 3000000:
                s.memo.clear()
                return s.right(c, close)
        return s.memo[k]

    def batch(s, pairs):
        L = [([s.cls] + a + [s.sep], b + [s.sep]) for a, b in pairs]
        n = max((len(a) + len(b) for a, b in L))
        n = min(MAXLEN, (n + 7) // 8 * 8)
        ii = np.full((len(L), n), s.pad)
        tt = np.zeros((len(L), n), int)
        mm = np.zeros((len(L), n), int)
        for i, (a, b) in enumerate(L):
            q = (a + b)[:n]
            ii[i, :len(q)] = q
            tt[i, len(a):len(q)] = 1
            mm[i, :len(q)] = 1
        arrays = {'input_ids': ii, 'token_type_ids': tt, 'attention_mask': mm}
        return {k: torch.from_numpy(v).cuda(non_blocking=True) for k, v in arrays.items()}

def train(a):
    os.makedirs(a.out, exist_ok=True)
    T = Text(a.base)
    torch.manual_seed(SEED)
    rows = [r for r in read('train') if r['y'] and len(r['c']) > 1]
    model = Ranker(a.base, len(T.tok)).cuda()
    per = math.ceil(len(rows) / GROUPS) if not a.limit else a.limit
    steps = per * EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, fused=True)
    sch = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    at = 0
    ck = f'{a.out}/last.pt'
    if os.path.exists(ck):
        z = torch.load(ck, map_location='cuda')
        model.load_state_dict(z['model'])
        opt.load_state_dict(z['opt'])
        sch.load_state_dict(z['sch'])
        at = z['step']
        log('continuing at step', at)
    log(len(rows), 'training mentions,', steps, 'steps')
    run = []
    began = time.time()
    first = at
    model.train()
    for e in range(EPOCHS):
        order = list(range(len(rows)))
        random.Random(SEED + e).shuffle(order)
        for s in range(per):
            g = e * per + s
            if g < at:
                continue
            rng = random.Random(SEED * 7 + g)
            pairs, sizes = ([], [])
            for i in order[s * GROUPS:(s + 1) * GROUPS]:
                r = rows[i]
                good = rng.choice(r['y'])
                bad = [j for j in range(len(r['c'])) if j not in r['y']]
                head = [j for j in bad if j < 10]
                pick = rng.sample(head, min(5, len(head)))
                rest = [j for j in bad if j not in pick]
                pick += rng.sample(rest, min(NEG - len(pick), len(rest)))
                L = T.left(r)
                pairs += [(L, T.right(*r['c'][j])) for j in [good, *pick]]
                sizes.append(1 + len(pick))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(**T.batch(pairs))
            loss = torch.stack([-torch.log_softmax(x.float(), 0)[0] for x in out.split(sizes)]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            run.append(loss.item())
            if (g + 1) % 200 == 0:
                rate = (g + 1 - first) / (time.time() - began)
                log(f'step {g + 1}/{steps} loss {np.mean(run[-200:]):.4f} {rate:.2f} steps/s, '
                    f'about {(steps - g - 1) / max(1e-09, rate) / 60:.0f} min left')
            if (g + 1) % 1000 == 0 or g + 1 == steps:
                state = {'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'step': g + 1}
                torch.save(state, ck + '.tmp')
                os.replace(ck + '.tmp', ck)
    torch.save(model.state_dict(), f'{a.out}/model.pt')
    done = {'base': a.base, 'steps': steps, 'mentions': len(rows), 'epochs': EPOCHS, 'groups': GROUPS, 'negatives': NEG,
            'maxlen': MAXLEN, 'lr': LR, 'seed': SEED, 'minutes': (time.time() - t0) / 60}
    json.dump(done, open(f'{a.out}/done.json', 'w'))
    log('trained')

def score(a):
    T = Text(a.base)
    model = Ranker(a.base, len(T.tok)).cuda()
    model.load_state_dict(torch.load(f'{a.out}/model.pt', map_location='cuda'))
    model.eval()
    rows = read(a.split)[:a.limit or None]
    assert not any(('y' in r for r in rows))
    memo, todo = ({}, [])
    for r in rows:
        L = tuple(T.left(r))
        for c in r['c']:
            k = (L, tuple(c))
            if k not in memo:
                memo[k] = None
                todo.append(k)
    todo.sort(key=lambda k: len(k[0]) + len(T.right(*k[1])))
    log(len(rows), 'mentions,', len(todo), 'distinct pairs')
    t = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), 512):
            b = todo[i:i + 512]
            x = T.batch([(list(L), T.right(*c)) for L, c in b])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = model.enc(**x).last_hidden_state[:, 0]
            # the last layer in full precision, so that rounding makes no ties
            v = model.out(h.float()).squeeze(-1).cpu().tolist()
            for k, x in zip(b, v):
                memo[k] = x
            if i // 512 % 200 == 199:
                log(f'{i + 512}/{len(todo)} {(i + 512) / (time.time() - t):.0f} pairs/s')
    with open(f'{a.out}/{a.split}.scores.jsonl.tmp', 'w') as f:
        for r in rows:
            L = tuple(T.left(r))
            f.write(json.dumps({'id': r['id'], 's': [round(memo[L, tuple(c)], 5) for c in r['c']]}) + '\n')
    os.replace(f'{a.out}/{a.split}.scores.jsonl.tmp', f'{a.out}/{a.split}.scores.jsonl')
    log('scored', a.split)

def main():
    global DATA
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("train", "score"))
    p.add_argument("--base", required=True, help="name or folder of the encoder")
    p.add_argument("--data", required=True, help="folder written by eval.trained.prepare")
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=("dev", "test"))
    p.add_argument("--limit", type=int, default=0, help="steps per epoch, or mentions to score, for a trial")
    a = p.parse_args()
    DATA = a.data
    {"train": train, "score": score}[a.what](a)


if __name__ == "__main__":
    main()
