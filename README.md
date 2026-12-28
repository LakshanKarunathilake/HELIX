<div align="center">

<img src="assets/logo.png" alt="HELIX Logo" width="220"/>

# HELIX

**H**ybrid **E**ntity **L**inking with **I**nteractive e**X**pert-in-the-loop Annotation

*A configurable, human-in-the-loop tool for linking entity mentions to a knowledge base —
combining hybrid dense + lexical retrieval, grounded LLM re-ranking, and knowledge-graph-aware review.*

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Node](https://img.shields.io/badge/Node-20-green)
![React](https://img.shields.io/badge/React-18-61dafb)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

</div>

---

## Overview

HELIX helps expert annotators link entity mentions in text to canonical entries in a
knowledge base (e.g. UMLS). Fully automated entity linking still falls short of the
precision curated resources need, so HELIX keeps a human in the loop while making each
decision as fast and as informed as possible:

- **Candidate retrieval** — dense search (SapBERT + FAISS), with an optional lexical strand
  (BM25 + character n-grams) for short mentions and abbreviations (`DM` → *Diabetes Mellitus*).
  Lexical search is switched on per knowledge base in a session.
- **Grounded LLM re-ranking** (optional) — a language model picks a candidate with a rationale
  and confidence, *constrained to the retrieved IDs* so it can never invent a concept. Answers
  are cached on disk; on any error HELIX falls back to the retrieval ranking.
- **Graph-aware review** (optional) — a Neo4j knowledge graph shows how the candidates connect
  to the picks already made in the document and flags *isolated* ones.
- **Document-level workflow** — the whole document as context, repeated words filled from the
  first decision, a check at the end of each document, multi-value picks, a configurable
  auto-select countdown and resumable sessions.
- **Teams** (optional) — invite-only accounts, reviewer adjudication and agreement statistics.

> HELIX is **domain-agnostic** — it works with any FAISS-indexable KB and any Neo4j graph.
> UMLS / biomedical is the running example.

---

## Architecture

```mermaid
flowchart LR
  UI["Web UI<br/>React + Vite :5173"] -->|/api| API["API<br/>FastAPI :8000"]
  API -->|dense · lexical| KB["KB server<br/>SapBERT+FAISS · BM25+n-gram<br/>:8765"]
  API -->|grounded rerank| LLM["LLM re-ranker<br/>(RAG, configurable)"]
  API -->|Cypher| NEO[("Neo4j<br/>knowledge graph")]
```

A session needs one search server. The LLM re-ranker and the graph are **optional** and set
per session.

---

## Quick start

This builds a demo index of disease names from the public
[MeSH](https://www.nlm.nih.gov/mesh/meshhome.html) vocabulary, so no UMLS licence is needed.
You need conda (or Python 3.11) and Node 20; the conda environment does **not** include Node.

```bash
git clone https://github.com/LakshanKarunathilake/HELIX.git
cd HELIX
conda env create -f environment.yml && conda activate helix
cd web && npm install && cd ..
```

Read NLM's [terms for MeSH data](https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html),
then download the descriptor file and build the index (this takes a few minutes).
`OMP_NUM_THREADS=1` prevents a crash on macOS:

```bash
mkdir -p data/mesh data/indexes
curl -fL -o data/mesh/desc2026.gz https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.gz
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python scripts/build_demo_index.py --mesh data/mesh/desc2026.gz --out data/indexes/mesh-diseases
./run.sh                                       # search server + API + web → http://localhost:5173
```

The first run downloads the SapBERT model. In the web page, create a **New session**, upload
[`scripts/demo_data/diseases.tsv`](scripts/demo_data/diseases.tsv) (mention column `mention`), and add a
knowledge base with the endpoint `http://127.0.0.1:8765/query`. Tick **Lexical (BM25 + n-gram)** to add the lexical strand.

`run.sh` streams all three logs and stops the services together on `Ctrl+C` (run it as
`./run.sh`, not `sh run.sh`). To start them one at a time instead:

```bash
python kb/server.py                           # 1. search server :8765
uvicorn api.main:app --reload --port 8000     # 2. API           :8000
cd web && npm run dev                         # 3. web           :5173
```

To use your own terminology, see the
[search server guide](docs/guides/search-server-setup.md) (`scripts/build_index_from_csv.py`
builds an index from a CSV of ids and names).

### Other ways to run

| Goal | Guide |
|---|---|
| All services in containers (needs your own index) | [docker/README.md](docker/README.md) |
| Host HELIX for a team | [deploy/hosted/README.md](deploy/hosted/README.md) |
| Connect your own search server to a hosted HELIX | [deploy/kb-kit/README.md](deploy/kb-kit/README.md) |

---

## Setup details

<details>
<summary><b>1. Python environment</b></summary>

```bash
conda env create -f environment.yml && conda activate helix
# or:
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
On Apple Silicon, if `faiss-cpu` fails via pip, install it from conda-forge
(`conda install -c conda-forge faiss-cpu`) and re-run pip.
</details>

<details>
<summary><b>2. Search server (SapBERT FAISS + lexical)</b></summary>

**`kb/config.yaml`** points at the demo index from the quick start. For your own index, copy it
to `kb/config.local.yaml` (git-ignored; `run.sh` uses it when it exists) and edit the copy:

```yaml
server: { host: "127.0.0.1", port: 8765 }
index:   { path: "/path/to/index/prefix" }     # no file extension
adapter: { path: null, name: null }             # set if the index was built with an adapter
lexical: { enabled: true }                      # builds the BM25 + n-gram index at startup
```

When you start the server by hand, pass `--config kb/config.local.yaml`. Single settings can
also be overridden with `--index_path`/`KB_INDEX_PATH`, `--adapter_path`/`KB_ADAPTER_PATH`,
`--host`/`KB_HOST` and `--port`/`KB_PORT`. See **[kb/SEARCH_SETUP.md](kb/SEARCH_SETUP.md)**.
</details>

<details>
<summary><b>3. LLM re-ranking (optional)</b></summary>

Set `ANTHROPIC_API_KEY` in the environment (or a per-session key in the Configure page),
then enable **LLM re-ranking** for a session. An OpenAI-compatible provider needs a Base URL;
the environment's `OPENAI_API_KEY` / `GEMINI_API_KEY` is used only when that URL equals
`HELIX_LLM_ENV_KEY_BASE_URL`. Model and prompt are configurable per session;
responses are cached on disk and fall back to retrieval top-1 on any error.
</details>

<details>
<summary><b>4. Neo4j graph (optional)</b></summary>

```bash
cp neo4j.example.yaml neo4j.yaml               # set uri / user / password / database + schema
```
Build the graph from UMLS (no dataset committed) — see **[graph/README.md](graph/README.md)**:
```bash
cp graph/graph_config.example.yaml graph/graph_config.yaml
python graph/build_graph.py                    # UMLS RRF → CSVs → Neo4j (with English names)
```
Then enable **Graph neighbourhood** for a session. To connect a graph you already have, see the
[Neo4j guide](docs/guides/neo4j-setup.md).
</details>

---

## Using HELIX

1. **New session** → upload a CSV/TSV, pick the mention column and context columns, add one
   or more knowledge bases, and switch on the LLM re-ranker or the graph if you want them.
2. **Annotate** — for each mention, pick one **or several** candidates (saved pipe-joined,
   e.g. `C0011849|C0011860`), type an ID by hand, or mark `NIL`. With auto-select on, the
   preselected candidate is saved when the countdown ends.
3. **Check the document** — review the picks before moving on (screens differ, see below).
4. **Export** — download `sessions/<name>/annotated.csv` at any time. Sessions are resumable.

### Which annotation screen you get

| | Document screen | Classic screen |
|---|---|---|
| **When** | one knowledge base and a document ID column, with no LLM re-ranking, review mode or gold preview | every other session |
| **Context** | the whole document | the row's context |
| **Graph** | on each candidate, the earlier picks it links to | floating graph panel |
| **Repeated words** | filled from the first decision (can be split off) | decided row by row |
| **End of document** | check screen listing the picks to look at | **Review document** graph, to spot isolated picks and switch IDs |

Admins and session owners (everyone, when sign-in is off) can switch a document-screen session
to the classic view with **Old view**, or by putting `/v1` in front of the path.

### Accounts and roles

By default HELIX has no sign-in: one person, one shared `annotated.csv` per session. For a
team, set `HELIX_AUTH=1` (the hosted deployment does this for you) to switch on invite-only
accounts with Google sign-in through Firebase. There are three roles: **admin** (manages
users and sessions, and can both annotate and review), **reviewer** (judges the annotators'
work by accepting or combining their answers row by row, sees agreement and downloads the final
export of reviewed rows; cannot annotate) and **annotator** (sees only the sessions they were
invited to, and only their own annotations, kept in
`sessions/<name>/annotations/<user_id>.csv`). Users, invitations, an append-only decision log
and the review decisions live in `sessions/helix.db`. Setup, bootstrapping the first admin,
inviting people and the known limits are in
[`deploy/hosted/README.md`](deploy/hosted/README.md); the design is in
[`docs/superpowers/specs/2026-11-25-user-management-design.md`](docs/superpowers/specs/2026-11-25-user-management-design.md).

With open sign-up switched on (`HELIX_OPEN_SIGNUP=1` on the API server), annotators can also
create their own sessions, connecting their own search server and, optionally, their own Neo4j
graph and LLM. The [search server](docs/guides/search-server-setup.md) and
[Neo4j](docs/guides/neo4j-setup.md) guides are also shown inside the app.

---

## Evaluation

Score the automatic pipeline against an already-annotated gold set (multi-gold, any-match):

```bash
cp eval/eval_config.example.yaml eval/eval_config.yaml   # gold file + columns + KB endpoint
python eval/score.py --config eval/eval_config.yaml
```

Reports **Acc@1** and **Recall@k** per configuration (lexical / dense / hybrid / hybrid+LLM)
with breakdowns by mention length and entity type. See **[eval/README.md](eval/README.md)**.

### Reproducing the journal article

The code behind the article's MedMentions and BC5CDR results, with its inputs and one command
per result, is in **[eval/README-article.md](eval/README-article.md)**. It is released as
[v2.1.0](https://github.com/LakshanKarunathilake/HELIX/releases/tag/v2.1.0); the trained encoder
adapter is on Hugging Face as
[biomedbert-lora-umls2025aa-synonyms](https://huggingface.co/lakshankarunathilake/biomedbert-lora-umls2025aa-synonyms).

---

## Project layout

```
HELIX/
├── web/                     # React + Vite + TypeScript front end
├── api/                     # FastAPI backend — retrieval, LLM re-rank, graph, sessions, review
├── eltool/                  # core library
│   ├── config.py            # KBConfig, SessionConfig (Pydantic)
│   ├── kb_client.py         # generic REST client for the KB server
│   ├── llm_reranker.py      # grounded LLM re-ranking (RAG)
│   ├── graph_client.py      # Neo4j neighbourhood + document subgraph queries
│   ├── store.py / session.py# I/O, resume logic, session paths
├── kb/                      # KB server (SAPBERT FAISS + BM25/n-gram lexical)
│   ├── server.py · search_sapbert_index.py · lexical_search.py · config.yaml
├── graph/                   # UMLS → Neo4j builder (with English concept names)
├── scripts/                 # demo index builders, mock server, maintenance scripts
├── tests/                   # Python tests (web tests sit beside their sources)
├── deploy/                  # hosted deployment and search-server kit
├── docs/                    # setup guides, data columns, design notes
├── eval/                    # evaluation harness (Acc@1 / Recall@k ablation)
├── docker/                  # Dockerfiles + nginx + compose docs
├── run.sh                   # launch KB + API + web together
├── docker-compose.yml · environment.yml
├── requirements.txt · requirements-api.txt · requirements-kb.txt
├── neo4j.example.yaml · neo4j.docker.example.yaml
└── sessions/                # created at runtime (one folder per session)
```

---

## Configuration files

| File | Purpose | Committed? |
|---|---|---|
| `kb/config.yaml` | search server: index/adapter paths, lexical on/off | yes (demo index) |
| `kb/config.local.yaml` | your own copy of the above | **git-ignored** |
| `neo4j.yaml` | Neo4j connection + graph schema | **git-ignored** (copy from `.example`) |
| `graph/graph_config.yaml` | UMLS→Neo4j build paths | **git-ignored** |
| `eval/eval_config.yaml` | gold file + columns + KB endpoint | **git-ignored** |
| `.env` | Docker secrets + host mounts | **git-ignored** |

Secrets (`neo4j.yaml`, `.env`, per-session API keys, `sessions/`) are excluded via
`.gitignore`.

---

## Output format

`sessions/<name>/annotated.csv` = all input columns + `annotator` + one column per KB.
Each KB value is a KB ID, several pipe-joined IDs (multi-match), a manual ID, or `NIL`.

| entity_text | document_id | annotator | UMLS |
|---|---|---|---|
| Lung | 25823274_en | lakshan | C4037972 |
| DM | d2 | lakshan | C0011849\|C0011860 |
| penicillin | d3 | lakshan | NIL |

---

## Development

```bash
pip install pytest && python -m pytest        # Python tests
cd web && npm test                            # web tests
```

To work on the web app or API without a search index, use the mock server, which returns
made-up candidates:

```bash
python scripts/mock_kb.py        # on :8765, no model needed
uvicorn api.main:app --reload --port 8000
cd web && npm run dev
```

---

## Citation

If you use HELIX, please cite the software release:

```bibtex
@software{helix2026,
  title   = {HELIX: Hybrid Entity Linking with Interactive eXpert-in-the-loop Annotation},
  author  = {Karunathilake, Lakshan and Takeda, Hideaki},
  year    = {2026},
  version = {2.1.0},
  url     = {https://github.com/LakshanKarunathilake/HELIX}
}
```

---

## License

The code is released under the [MIT License](LICENSE).

> **Note on data:** UMLS and other biomedical resources require their own licenses from the
> National Library of Medicine. No licensed datasets are included in this repository.
