# Type-known dense retrieval (evaluation only)

If each mention's type is known, how much does it help to restrict the dense search to that type,
and is it better to filter inside the search than after it? Journal draft: Sec. "Restricting the
search to the given type" and Table `tab:typesearch`. Nothing here changes the KB server or the
annotation tool.

Outputs are UMLS-derived and go to the git-ignored `eval/out/type-filter/` (and, for the re-ranker
lists, `eval/out/trained-graph-exact/`). Licensed data and
the dense indexes are read from `UMLS_META`, `UMLS_SEMGROUPS` and `SAPBERT_INDEXES` (see
`eval/paths.py`). The mention tables in `eval/out/typescope/` come from `eval/run_type_scoped_baseline.py`.

## Type-search experiment (dev and test, nothing tuned)

Run each step in its own process: faiss and torch crash together on macOS.

```bash
python eval/type_filter/encode.py              # mention vectors (torch)
python eval/type_filter/build_type_cache.py    # per-name semantic types
eval/type_filter/run_all.sh                    # searches (faiss), then score.py
```

`search.py exact|ivf|mech <dataset>`: exact search per type scheme with the filter before or after,
the IVF index at several `nprobe`, and the FAISS mechanisms (search-time ID filter, per-type
sub-index, exact flat index). `score.py <datasets>` writes `results/*.tsv`.

## Re-ranker candidate lists (train and dev only)

`rebuild_pools.py` rebuilds the trained re-ranker's top-10 lists with an exact search restricted to
the mention's type before ranking:

```bash
python eval/type_filter/rebuild_pools.py queries
python eval/type_filter/encode.py --pools
python eval/type_filter/rebuild_pools.py search
python eval/type_filter/rebuild_pools.py dump
```
