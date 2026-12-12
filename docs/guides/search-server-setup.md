# Set up your own FAISS search server

HELIX finds candidate concepts for each mention by calling a **search server** that you run. Your
index stays on your machine; HELIX sends it only the mention text. This guide takes you from
nothing to an address you can paste into a HELIX session.

```
HELIX (hosted)  ──https──▶  your public address  ──▶  your search server  ──▶  your FAISS index
   sends {"label": "COPD", "top_k": 10}                   (this guide)
```

If you only want to read what HELIX calls, see [`docs/kb-contract.md`](../kb-contract.md).

## What you need

| You need | Notes |
| --- | --- |
| A computer or server that stays on | Linux or macOS. CPU is enough. |
| Docker with Compose | The server runs in the container built from `docker/Dockerfile.kb` (about 2.3 GB). |
| Disk and memory for the index | The demo MeSH disease index has 58,284 terms and its file is 179 MB. Expect a size in proportion to your number of terms (each term is one 768-number vector). |
| Internet access the first time | The server downloads the search model, `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` (about 419 MB), and keeps it. |
| A public `https` address with a valid certificate | HELIX refuses `http`, private addresses and self-signed certificates for search servers. Step 4 shows one way. |
| A secret token | HELIX sends it with every request so only HELIX can use your server. |

## Step 1. Get the code

```bash
git clone https://github.com/LakshanKarunathilake/HELIX.git
cd HELIX/deploy/kb-kit
cp .env.example .env
```

Open `.env` and set:

| Setting | Meaning |
| --- | --- |
| `INDEX_HOST_DIR` | Full path of the folder that will hold your index files. |
| `INDEX_PREFIX` | The index name without an extension, for example `mesh-diseases`. |
| `ADAPTER_HOST_DIR` | The folder of your fine-tuned SapBERT adapter. Only for an index that was built with an adapter; see the note below if yours was not. |
| `KB_AUTH_TOKEN` | A secret. Make one with `openssl rand -hex 32`. Keep it private. |

**An index without an adapter** (the MeSH index in step 2 is one): the kit's
`docker-compose.yml` as it stands always passes `KB_ADAPTER_PATH`, which makes the server load an
adapter even when the index was built without one. For such an index, delete these two lines
from the `kb` service in `docker-compose.yml` before you start it: the `KB_ADAPTER_PATH:
/data/adapter` line under `environment`, and the `${ADAPTER_HOST_DIR}:/data/adapter:ro` line under
`volumes`. Making the adapter optional in the kit is planned with the self-service sessions
feature, and this note will go away then.

## Step 2. Build an index

An index is three files with the same prefix: `<prefix>.faiss`, `<prefix>_metadata.pkl` and
`<prefix>_config.json`.

### Option A. MeSH diseases (ready-made builder)

1. Read NLM's [terms for MeSH data](https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html).
2. Download the MeSH descriptor file (`desc2026.gz`) from
   <https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/> and check it:
   ```bash
   mkdir -p mesh && curl -fL -o mesh/desc2026.gz \
     https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.gz
   gzip -t mesh/desc2026.gz && echo "download is complete"
   ```
   NLM moves a year's files to an archive path once the next year's are published, so check
   NLM's site if the address stops working.
3. Build the index in a one-off container (this embeds every disease term on the CPU and can take
   a while; it prints progress every 3,200 terms):
   ```bash
   docker compose run --rm --no-deps \
     -v "$PWD/mesh:/data/mesh:ro" -v "<your INDEX_HOST_DIR>:/data/out" \
     kb python scripts/build_demo_index.py --mesh /data/mesh/desc2026.gz --out /data/out/mesh-diseases
   ```
   It ends with `Indexed <number> terms to /data/out/mesh-diseases`. Use `mesh-diseases` as
   `INDEX_PREFIX`. The build runs as root, so on Linux you need `sudo` to delete or replace the files
   later.

### Option B. Your own terminology

The server reads any index in the same three-file format:

* `<prefix>.faiss`: a FAISS inner-product index of L2-normalised 768-number vectors, one per term.
* `<prefix>_metadata.pkl`: a Python pickle of a list with one record per vector, in the same order.
  Each record has `entity_id`, `primary_alias`, `all_aliases`, `original_aliases`,
  `processed_text` (the term that was embedded), `index_id`, `semantic_groups`, `semantic_types`
  and `definition`. The first three are what HELIX uses; the rest may be empty.
* `<prefix>_config.json`: `model_name`, `embedding_dim`, `normalized: true`, `max_length` and the
  other fields that `scripts/build_demo_index.py` writes. Copy its output as the template.

A helper that builds these files from a CSV of ids and names, `scripts/build_index_from_csv.py`,
is planned with the self-service sessions feature; this guide will be updated with its command
when it exists. Until then, adapt `scripts/build_demo_index.py` (its `entries()` function builds
the records).

The concept ids in your index must be the same ids you use as `cui` in your Neo4j graph, or the
graph cannot connect the candidates. See [the Neo4j guide](neo4j-setup.md).

## Step 3. Start the server

```bash
docker compose up -d --build
docker compose logs -f kb
```

The first start loads the model and the index before it opens its port, which can take a few
minutes, and errors or refused connections during that time are normal. When it is ready, check
it on your machine:

```bash
curl -s http://127.0.0.1:8765/health
```

You want `"status": "ok"` and your number of terms under `index`. Then try a search:

```bash
curl -s -X POST http://127.0.0.1:8765/query \
  -H "Authorization: Bearer <your token>" -H "Content-Type: application/json" \
  -d '{"label": "type 2 diabetes", "top_k": 5}'
```

The port is published only on your own machine (`127.0.0.1`), so nothing is public yet.

## Step 4. Give it a public https address

HELIX can only reach a public `https` address with a certificate browsers trust. The kit includes
a Cloudflare Tunnel, which needs no open ports:

1. In Cloudflare Zero Trust, create a tunnel and copy its token into `CF_TUNNEL_TOKEN` in `.env`.
2. In the tunnel's Public Hostname, point your hostname (for example `kb.example.com`) at
   `http://kb:8765`.
3. Start it with the tunnel: `docker compose --profile tunnel up -d`.
4. Check from outside: `curl https://kb.example.com/health`.

Any other way of putting a trusted https certificate in front of port 8765 also works (a reverse
proxy such as Caddy or nginx on a server with a domain name, for example). Do not publish port 8765
itself to the internet without https.

## Step 5. Add it to your HELIX session

In the **Your search server** section of the new session form, enter:

| Setting | Value |
| --- | --- |
| Address | `https://kb.example.com/query` |
| Method | `POST` |
| request_template | `{"label": "{label}", "top_k": {top_k}}` |
| response_path | `results` |
| id_field | `id` |
| label_field | `label` |
| score_field | `score` |
| Authorization header | `{"Authorization": "Bearer <your token>"}` |

Use **Test connections** before you create the session.

## Keeping it safe and running

* Keep the token secret. Anyone with it can query your server. To change it, edit `.env`, run
  `docker compose up -d`, and update the header in your HELIX session.
* The server restarts by itself after a reboot. To stop it: `docker compose down`. To update it:
  `git pull` then `docker compose up -d --build`.
* HELIX sends one search per mention, so a large session means many requests. A server that is
  switched off or asleep makes the session show "no candidates".

## If something goes wrong

| What you see in HELIX | Likely cause and fix |
| --- | --- |
| "That address isn't public https" | The address starts with `http`, names a private or local machine, or resolves to one. Use the public https hostname from step 4. |
| Connection or certificate error | The tunnel or proxy is down, or the certificate is not trusted. Check `curl https://<host>/health` from another network. |
| `401 unauthorized` | The Authorization header is missing or does not match `KB_AUTH_TOKEN`. |
| Test works but no candidates appear | The `request_template`, `response_path` or field names do not match the table in step 5. |
| 502 or 530 right after a start | The index is still loading. Wait for `docker compose logs kb` to show it is ready. |
| Candidates found but the graph panel is empty | The ids in the index do not match the `cui` values in your graph. |
