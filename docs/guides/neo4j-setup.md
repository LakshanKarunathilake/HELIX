# Set up your own Neo4j graph

A HELIX session can use a graph of related concepts to decide between candidates that the search
server cannot tell apart. The graph is **optional**, and it is yours: HELIX connects to your Neo4j
server and only reads from it.

```
HELIX (hosted)  ──encrypted Bolt──▶  your Neo4j address  (neo4j+s://host:7687)
```

## What HELIX expects in the graph

By default HELIX looks for this shape:

```
(:Concept {cui, name}) -[:RELATES_TO {rel}]- (:Concept {cui, name})
```

| Item | Default | Meaning |
| --- | --- | --- |
| Node label | `Concept` | One node per concept. |
| Id property | `cui` | **Must equal the ids your search server returns.** This is how a candidate finds its node. |
| Name property | `concept` (use `name` if your nodes have it) | The name shown in the graph panel; falls back to the id. |
| Relationship type | `RELATES_TO` | Relationships are read in both directions. |
| Relationship property | `rel` | The kind of relation, for example `parent`, `child`, `see_related`. |

If your graph uses other names, you can change all five in the **Your graph** section of the
session form. You can also limit the graph to some relation kinds (include or exclude by `rel`).

## What you need

| You need | Notes |
| --- | --- |
| Neo4j 5, Community or Enterprise | Community has only the default database, `neo4j`, and one user account. |
| An address HELIX can reach over an **encrypted** connection | `neo4j+s://` or `bolt+s://` with a certificate that is valid for your host name, or `neo4j+ssc://` / `bolt+ssc://` if the certificate is self-signed. Plain `bolt://` and `neo4j://` are refused. |
| A strong password | HELIX stores it on the server, and keeps it write-only. |

HELIX also refuses addresses that resolve to private or local machines, so the server must be
reachable from the public internet on its Bolt port (7687 by default).

## Step 1. Choose where Neo4j runs

* **AuraDB (managed Neo4j).** The simplest choice: it gives you a `neo4j+s://` address with a
  valid certificate and handles the encryption and the password for you.
* **Your own server.** Run Neo4j yourself and give its Bolt connector a TLS certificate (step 2).
* **Cloudflare Tunnel does not work for Neo4j.** The tunnel in the search server kit carries only
  web traffic, not Bolt.

For a quick start on your own machine, the kit can start Neo4j Community:

```bash
cd deploy/kb-kit
# set NEO4J_PASSWORD in .env first (copy .env.example to .env if you have not)
docker compose --profile graph up -d
```

Its ports are published on `127.0.0.1` only, so it is not reachable from outside until you do
step 2.

## Step 2. Make it reachable and encrypted (own server only)

1. Get a TLS certificate for a host name that points at your server (for example from Let's
   Encrypt). Put the private key and the certificate where Neo4j can read them.
2. Turn on a TLS policy for Bolt and require it. In Neo4j 5 the settings are
   `dbms.ssl.policy.bolt.enabled=true` (with the policy's `base_directory` holding `private.key`
   and `public.crt`) and `server.bolt.tls_level=REQUIRED`. Check the names against Neo4j's manual
   for your version: <https://neo4j.com/docs/operations-manual/current/security/ssl-framework/>.
3. Open port 7687 to the internet and nothing else (not 7474, the browser interface).
4. Your address is now `neo4j+s://<your host>:7687`. If you used a self-signed certificate, use
   `neo4j+ssc://<your host>:7687` instead.

If you cannot get a certificate, a service that carries raw TCP over TLS, such as `ngrok tcp 7687`,
can stand in; use the `+ssc` address it gives you.

## Step 3. Put data in the graph

The password must be at least 8 characters, and the database should hold only this graph: the
loading tools below **delete every `:Concept` node** at the address you give them.

### Option A. The MeSH disease graph (ready-made builder)

This builds a small graph from NLM's MeSH descriptor file: one node per disease, linked to its
parents, children and "see related" descriptors. Get the file as in step 2A of
[the search server guide](search-server-setup.md), then, from the repository root:

```bash
pip install neo4j
export NEO4J_PASSWORD='<your password>'
python scripts/build_demo_graph.py --mesh mesh/desc2026.gz \
  --uri neo4j+s://<your host>:7687 --user neo4j
```

It prints `Loaded <n> concepts and <n> relationships into <address>`. Before it writes anything it
counts `:Concept` nodes whose `cui` is not a MeSH `D...` id and stops if there are any; add
`--replace` only if you really mean to wipe them. The ids it creates (`D003920` and so on) match
the MeSH index from the search server guide.

### Option B. Your own graph

Prepare two CSV files:

| File | Columns |
| --- | --- |
| Nodes | `concept:ID`, `name`, `cui`, `:LABEL` (`Concept`). `cui` is your concept id. |
| Relationships | `:START_ID`, `rel`, `:END_ID`, `:TYPE` (`RELATES_TO`). |

Load them into a running server over Bolt with the loader (it also creates the index on `cui`).
Its connection comes from a `neo4j.yaml` file (copy `neo4j.example.yaml`, then fill in your
address, user and password); `--user` and `--password` (or `NEO4J_ADMIN_USER` and
`NEO4J_ADMIN_PASSWORD`) override the account when loading needs an administrator login.

```bash
# Community, or any server where the database already exists
python graph/load_neo4j.py --database neo4j --no-create-db \
  --nodes my_nodes.csv --relationships my_relations.csv

# Enterprise, creating a new database called "mygraph"
python graph/load_neo4j.py --database mygraph \
  --nodes my_nodes.csv --relationships my_relations.csv
```

Run it with `--dry-run` first to see the plan. For a very large graph, `graph/README.md` also
describes the offline `neo4j-admin` import.

Without the loader, create this index yourself so lookups are fast:

```cypher
CREATE CONSTRAINT concept_cui IF NOT EXISTS FOR (c:Concept) REQUIRE c.cui IS UNIQUE;
```

## Step 4. Check it

In Neo4j's browser or `cypher-shell`:

```cypher
MATCH (c:Concept) RETURN count(c);
MATCH (c:Concept)-[r:RELATES_TO]-(d:Concept) RETURN c.cui, r.rel, d.cui LIMIT 5;
MATCH (c:Concept {cui: 'D003920'}) RETURN c;   // use an id that your search server returns
```

The first should match the number you loaded, and the id in the last should exist.

## Step 5. Add it to your HELIX session

In the **Your graph** section of the new session form, enter:

| Setting | Value |
| --- | --- |
| Address | `neo4j+s://<your host>:7687` |
| User | `neo4j` (or the account you made) |
| Password | your password |
| Database | leave blank for the default |

Use **Test connections** before you create the session.

## Keeping it safe

* Use a password that you use nowhere else. On Community there is a single full-rights account, so
  the account HELIX uses can change anything in that database: give HELIX a Neo4j instance that
  holds nothing else of value. (Role-based read-only accounts are an Enterprise feature.)
* Keep port 7474 closed and update Neo4j when it publishes security fixes.
* If you change the password, update it in your HELIX session.

## If something goes wrong

| What you see in HELIX | Likely cause and fix |
| --- | --- |
| "The graph connection must be encrypted" | The address starts with `bolt://` or `neo4j://`. Use `neo4j+s://` (or `+ssc` for a self-signed certificate). |
| "That address isn't public" | The host name points to a private or local address. Use a public name, from step 2. |
| Authentication failed | Wrong user or password. |
| Certificate error | The certificate is not valid for the host name you typed, or has expired. Renew it, or use `+ssc` for a self-signed one. |
| Connected, but the graph panel is empty | The ids of your candidates are not in the graph: check that `cui` values equal the search server's ids and that the label, property and relationship names match your settings. |
| Test passes but a database error appears | On Community, leave Database blank. A named database needs Enterprise. |
