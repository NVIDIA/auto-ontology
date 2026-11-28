<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run with local models

Auto Ontology has no built-in model endpoint. You name an endpoint and a model
for each of four roles, and the backend and ingestion service refuse to start
until all four are set. This page shows how to point them at servers you run, and
how to check that nothing leaves your network.

## What leaves the process

With a hosted endpoint, these go to that endpoint:

- **Compilation:** table and column names, types and descriptions, and up to 20
  distinct sample values per key column.
- **Questions:** the user's question, the metadata and stored values the agent
  retrieves for it, and the results of the queries it runs to look at the data.
- **Embeddings:** the text of every table, column, term, and SQL attribute, and
  every question.

With local models, the same data goes to the servers you configure and nowhere
else. The source databases are read by Auto Ontology itself; they never go to a
model server except as the sample values above.

## The four roles

| Role            | Needs                                                                                   | Variables                                       |
| --------------- | --------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `REASONING`     | Chat completions, with tool calling and long context                                    | `REASONING_ENDPOINT`, `REASONING_MODEL`         |
| `NON_REASONING` | Chat completions; a smaller or faster model is fine                                     | `NON_REASONING_ENDPOINT`, `NON_REASONING_MODEL` |
| `EMBED`         | An OpenAI-compatible `/v1/embeddings` endpoint                                          | `EMBED_ENDPOINT`, `EMBED_MODEL`                 |
| `RERANK`        | A `POST /rerank` endpoint (`query` and `documents` in, `results[].relevance_score` out) | `RERANK_ENDPOINT`, `RERANK_MODEL`               |

Each role also takes `<ROLE>_API_KEY`. A local server that does not check keys
still needs a non-empty value, such as `not-needed`. Any field you leave unset
falls back to `DEFAULT_MODELS_<FIELD>`, so set `DEFAULT_MODELS_ENDPOINT` and
`DEFAULT_MODELS_MODEL` once for both chat roles, and set `EMBED_*` and `RERANK_*`
yourself: those two are different APIs from chat.

The chat endpoint is the base URL of an OpenAI-compatible server, usually ending
in `/v1`. The rerank endpoint is the full URL of the ranking route, ending in
`/rerank`.

Constraints to check before you pick models:

- **Embedding size.** The vector store creates its embedding column with 2048
  dimensions (the `vector_size` default in `auto_ontology/vdb/postgres.py`). Use
  an embedding model that returns 2048-dimension vectors. Other sizes have not
  been tested here and may be refused by Postgres.
- **One embedding model.** Ingest and query must use the same one. If you change
  it, re-ingest.
- **Embedding request.** Each request also carries `input_type`, `truncate`, and
  `modality` in the body. Most OpenAI-compatible servers ignore fields they do
  not know; if yours rejects them, that is a server setting to change.

## Structured output

Auto Ontology asks the chat models for JSON that matches a schema. By default it
sends `response_format` (and, for NVIDIA clients, `guided_json` and `nvext`) so
the server enforces the schema. Many local servers reject these, or accept them
and ignore them. Two things can then go wrong: the call fails, or the reply is
not what the schema asks for.

Set this for a server that does not support those parameters:

```dotenv
STRUCTURED_OUTPUT_MODE=prompt
```

In `prompt` mode Auto Ontology puts the JSON schema in the prompt, sends none of
those parameters, and checks the reply itself. It removes markdown fences,
surrounding prose, and `<think>` blocks, then validates the JSON against the
schema. An invalid reply gets one retry that says what was wrong. A second
invalid reply raises an error, and semantic compilation ends with an error
instead of a result with missing descriptions. The default is `native`.

A model that cannot follow a JSON schema from the prompt alone fails loudly in
this mode. Use a larger model for the `REASONING` role.

## Example: one OpenAI-compatible server for chat

Any server that speaks the OpenAI chat API works. These are the usual choices;
see each project's documentation for the exact flags of your version.

| Server                   | Chat endpoint          | Embeddings               | Rerank                                            |
| ------------------------ | ---------------------- | ------------------------ | ------------------------------------------------- |
| vLLM                     | `http://host:8000/v1`  | Serve an embedding model | `/rerank` with a reranker model                   |
| Ollama                   | `http://host:11434/v1` | `/v1/embeddings`         | None; use another server for `RERANK`             |
| llama.cpp `llama-server` | `http://host:8080/v1`  | Start with `--embedding` | `/rerank` with `--reranking` and a reranker model |

A server serves one model per process in most cases, so chat, embeddings, and
rerank are usually three processes on three ports.

```dotenv
DEFAULT_MODELS_ENDPOINT=http://chat-server:8000/v1
DEFAULT_MODELS_MODEL=your-chat-model
DEFAULT_MODELS_API_KEY=not-needed

EMBED_ENDPOINT=http://embed-server:8001/v1
EMBED_MODEL=your-embedding-model
EMBED_API_KEY=not-needed

RERANK_ENDPOINT=http://rerank-server:8002/rerank
RERANK_MODEL=your-rerank-model
RERANK_API_KEY=not-needed

STRUCTURED_OUTPUT_MODE=prompt
```

`NON_REASONING_*` and `REASONING_*` take the same fields when the two roles
should use different models.

From inside Docker Compose, `localhost` is the container itself. Use the service
name of a server on the compose network, or `host.docker.internal` for a server on
the host (on Linux, add `extra_hosts: ["host.docker.internal:host-gateway"]` to
the service).

Reranking is used only while compiling bridge-table SQL attributes, not to answer
questions.

### Helm

Set the same values in the chart: `defaultModelsEndpoint`, `defaultModelsModel`,
`defaultModelsApiKey`, `embedEndpoint`, `embedModel`, `rerankEndpoint`,
`rerankModel`, and `structuredOutputMode`.

## Check that nothing leaves

Do this once per deployment, and again after you change models or upgrade.

The idea: run the stack on a network that has no route to the internet, watch the
traffic anyway, and confirm that no packet is addressed to a public address and
no DNS query names a host outside your network.

1. Create an isolated network. A Docker network marked `internal` has no route
   out of the host:

   ```yaml
   # docker-compose.isolated.yml
   networks:
     default:
       internal: true
   ```

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.isolated.yml up -d
   ```

   Put your model servers on the same network, or give the stack a way to reach
   them that stays inside your network. Pull every image before you start; an
   isolated network cannot pull. Published ports may not work on an
   internal network (check on your Docker version), so reach the web app from a container on the same network, or from a
   reverse-proxy container attached to both the internal network and a network of
   your choice, set not to forward its own outbound requests.

2. Run a positive control. A check that cannot see traffic proves nothing. From
   a container on the isolated network, confirm that an outside address fails:

   ```bash
   docker compose exec backend python -c \
     "import urllib.request as u; u.urlopen('https://example.com', timeout=5)"
   ```

   This must fail. On an internal network the container also has no default
   route, and an outside name does not resolve. Then repeat the capture below once on a network that does
   have a route and confirm it does show the outside traffic. If it shows none,
   fix the capture before you trust it.

3. Start a capture that shares the network of the container you watch. Any image
   that ships `tcpdump` works. Run one per container: backend, ingestion service,
   and frontend.

   ```bash
   docker run -d --name egress-backend --net container:<backend-container> \
     --cap-add NET_ADMIN --cap-add NET_RAW <image-with-tcpdump> \
     tcpdump -ni any -w /tmp/egress.pcap
   ```

   On a Linux host you can instead capture the whole network on its bridge
   interface, `br-` followed by the first 12 characters of
   `docker network inspect -f '{{.Id}}' <network>`. On Docker Desktop the bridge
   is inside a virtual machine, so use the per-container capture.

4. Exercise everything that calls a model: run an ingest, run semantic
   compilation, open the web app, and ask several questions, including one that
   needs the rerank step and one that uses a follow-up.

5. Stop the capture and read it:

   ```bash
   docker stop egress-backend
   docker cp egress-backend:/tmp/egress.pcap .

   # Any packet addressed outside the private ranges.
   tcpdump -nr egress.pcap \
     'not (dst net 10.0.0.0/8 or dst net 172.16.0.0/12 or dst net 192.168.0.0/16 or dst net 127.0.0.0/8)'

   # Every DNS query: only names inside your network should appear.
   tcpdump -nr egress.pcap 'udp port 53'
   ```

   Both should list nothing that is not your own. If your model servers use
   addresses outside the ranges above, add them to the filter. TLS handshakes
   also show the server name, which you can list with
   `tcpdump -nr egress.pcap 'tcp port 443'` plus a TLS-aware viewer.

6. Alternatively, log DNS on the resolver your containers use and read the
   queries there. A name that is not one of yours is a lead to follow.

What this proves: during the capture, those containers sent nothing outside the
network. What it does not: traffic from containers you did not capture, paths you
did not exercise, and behavior after an upgrade. Image pulls and package installs
happen before the run, so they are not covered either.
