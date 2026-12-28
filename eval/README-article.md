# Evaluation code of the journal article

The programs behind the article's results on MedMentions (UMLS) and BC5CDR (MeSH). Run them from the root of the repository
with Python 3.12; `pip install -r eval/requirements-article.txt` installs the versions the results were computed with.

Nothing licensed is included: no UMLS file, no index, no candidate list, no model answer, no result file. With the inputs below
the programs rebuild them under `eval/out/`, which git ignores.

## Inputs

| What | Where from | Variable (default) |
|---|---|---|
| UMLS 2025AA `META` folder: `MRCONSO`, `MRREL`, `MRSTY`, `MRDEF`, `MRCUI` | NLM, needs a UMLS licence | `UMLS_META` (`data/umls/META`) |
| `SemGroups.txt` | UMLS Semantic Network | `UMLS_SEMGROUPS` (`data/umls/SemGroups.txt`) |
| BC5CDR in PubTator form | the authors of BC5CDR | `BC5CDR_PUBTATOR` (`data/CDR_Data/CDR.Corpus.v010516`) |
| MedMentions ST21pv in PubTator form, with its split lists | the authors of MedMentions | arguments of the programs below |
| Adapter of the encoder | [biomedbert-lora-umls2025aa-synonyms](https://huggingface.co/lakshankarunathilake/biomedbert-lora-umls2025aa-synonyms) on Hugging Face, with its training settings | `--adapter_path` of the index builder |
| The two name indexes | built here, next section | `SAPBERT_INDEXES` (`data/indexes`) |

`HELIX_DATA_ROOT` moves `data/` and `eval/out/` of the newer programs (`eval/debate`, `link_counts`, `mesh_ids`, `revision`,
`trained`, `type_filter`) to another folder; the older scripts directly in `eval/` always use `eval/out/`, so leave it unset for
a full rebuild. The BC5CDR results need MeSH names only, but
these programs read MeSH from the UMLS files.

## From the inputs to the candidate lists

faiss and torch crash in one process on macOS, so encoding and searching are separate steps.

```bash
# 1. The adapter, the names, then the two indexes (about 1.5 hours for UMLS on an Apple M4 Max)
hf download lakshankarunathilake/biomedbert-lora-umls2025aa-synonyms --local-dir data/adapter
python eval/build_umls_full_dict.py "$UMLS_META" --out eval/out/umls_full.dict.csv
python -m eval.index.mesh_names "$UMLS_META/MRCONSO.RRF" eval/out/full_mesh_eng.csv
for x in "umls_full.dict umls_full_2025aa" "full_mesh_eng full_mesh_eng_adapter"; do set -- $x
  python eval/index/create_sapbert_index.py --csv_path eval/out/$1.csv --index_name $2 --output_dir data/indexes/$2 \
    --model_name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext --adapter_path data/adapter \
    --index_type IVF --max_length 25 --batch_size 64
done

# 2. Mentions: eval/out/<corpus>.input.csv, columns document_id, entity_type, entity_text, entity_span, gold_cui
python eval/build_medmentions_session.py <corpus_pubtator.txt>
python eval/build_bc5cdr_sessions_input.py <bc5cdr-chemical folder>        # and bc5cdr-disease; see its docstring for the layout

# 3. Approximate-search lists: the pools of the running search server (kb/), then abbreviations
python eval/run_type_scoped_baseline.py fetch --dataset <corpus> --kb http://127.0.0.1:8765
python eval/run_hint_analysis.py expand --dataset <corpus>

# 4. Exact-search lists: train and dev, then test
python eval/type_filter/build_type_cache.py
python eval/type_filter/rebuild_pools.py queries && python eval/type_filter/encode.py --pools
python eval/type_filter/rebuild_pools.py search                           # about 45 GB of memory for UMLS
for step in queries encode search dump kb; do python -m eval.revision.build_lists $step; done
```

`<corpus>` is `medmentions`, `bc5cdr-chem` or `bc5cdr-dis`. The MedMentions split lists go to `eval/out/medmentions_splits/`.
The docstrings of `run_type_scoped_baseline.py` and `run_hint_analysis.py` give their remaining arguments.

## Command per result

| Result | Program |
|---|---|
| Exact against approximate search, filter before or after | `eval/type_filter/` (its README has the steps) |
| Retrieval, dictionary size, noisy types | `python -m eval.revision.retrieval prepare`, `search`, `score` |
| Corpora, indexes, graph inventory | `python -m eval.revision.inventory corpora`, `index`, `graph` |
| Tie-breakers, effect of a fixed order | `python -m eval.revision.graph picks`, `run dev`, `run test` |
| What the model is shown | `python -m eval.revision.llm_snapshots build` |
| One call per mention | `python -m eval.revision.runner.single` (standard library only, runs next to the model) |
| Scenarios | `python -m eval.revision.scenarios select --run A`, `test --run B`, `test --run C --name medgemma` |
| The tool as deployed | `python -m eval.revision.deployed encode`, `search`, `graph`, `run` (needs the git history) |
| Causes of the remaining errors | `python -m eval.revision.errors dev`, `test` |
| Tree re-ranker | `python -m eval.trained.tree tune`, `predict`, `documents` |
| Sentence ranker | `python -m eval.trained.prepare`, then `eval/trained/ranker.py` on a GPU |
| Combining the trained re-rankers | `python -m eval.trained.choose first`, `lists`, `select`, `test` |
| Tables and figures | `python -m eval.revision.make_tables` |
| Table of five models | `python -m eval.debate.compare_models` |
| Debate, all models | `python -m eval.debate snapshot`, `run`, `analyze` |
| Relation arms | `python -m eval.debate.relsnap`, then `python -m eval.debate.relexp run`, `analyze` |
| Candidate expansion | `eval/run_graph_expansion.py` |
| Ablations of the graph rule | `eval/run_graph_scoring.py score` |
| Graph latency | `eval/measure_graph_cost.py` |
| What link counts can separate | `eval/link_counts/`: `dump_pools`, `scan_mrrel`, `headroom`, `shuffle_ctl` |
| Current numbers for retired MeSH ids | `python -m eval.mesh_ids.build fetch`, `map` |

`eval/mesh_ids/mesh_old_to_new.json` is the table of 75 retired MeSH ids that the article mentions. It holds public MeSH ids only.

## Words used in the code

- **strong lists**: the exact-search lists, filtered by type before ranking. The article's main results use them.
- **old lists**: the approximate-search lists (one of the index's clusters is searched, the type filter comes after). The
  debate, the relation arms, the ablations and the link counts use them.
- **runs A, B, C**: one call per mention with Qwen3.8-27B on dev (A) and on test (B), and with MedGemma 2 26B on test (C).
- **round 2**: the trained re-rankers, `eval/out/revision/round2/`.
- **old ids**: the annotated ids as published. Unless a program says otherwise, scores use the updated ids.

## Rules written down before the results

`eval/revision/PROTOCOL.md` and `PROTOCOL-2.md` are unchanged copies, so they still name working folders and a results ledger
that are not part of the release. `PROTOCOL.sha256` logs their checksums; the last entry of each file is the released text.

## Not included

- The scripts that queued and supervised jobs on the authors' model server. The runners do the work; any server with an
  OpenAI-compatible API can be used.
- The model answers and the result files. Answers and lists for MedMentions quote UMLS names.

## Tests

```bash
python -m pytest tests -k "debate or revision or trained or mesh_ids or evaluation_paths"
```

They use small made-up data and need none of the inputs above.
