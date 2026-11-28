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

- **Compilation:** table and column names, types and descriptions, and sample
  values: the most common values of each column that is not tagged PII (5 by
  default, up to 25 distinct values for a low-cardinality text column), and up to
  20 distinct values of each suspected key column.
- **Questions:** the user's question, the metadata and stored values the agent
  retrieves for it, and the results of the queries it runs to look at the data.
- **Embeddings:** the text of every table, column, term, and SQL attribute, and
  every question.

With local models, the same data goes to the servers you configure and nowhere
else. The source databases are read by Auto Ontology itself. What reaches a
model server from them is the sample values above and the query results the
agent reads while it answers; KumoRFM, if you set `KUMO_RFM_API_URL`, is a
separate hosted service that receives table rows.

## The four roles

| Role            | Needs                                                                                   | Variables                                       |
| --------------- | --------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `REASONING`     | Chat completions, with tool calling and long context                                    | `REASONING_ENDPOINT`, `REASONING_MODEL`         |
| `NON_REASONING` | Chat completions; a smaller or faster model is fine                                     | `NON_REASONING_ENDPOINT`, `NON_REASONING_MODEL` |
| `EMBED`         | An OpenAI-compatible `/v1/embeddings` endpoint                                          | `EMBED_ENDPOINT`, `EMBED_MODEL`                 |
| `RERANK`        | A `POST /rerank` endpoint (`query` and `documents` in, `results[].relevance_score` out) | `RERANK_ENDPOINT`, `RERANK_MODEL`               |

Each role also takes `<ROLE>_API_KEY`. The key is optional: a local server that
does not check keys needs none, and a placeholder such as `not-needed` is also
fine. Any field you leave unset
falls back to `DEFAULT_MODELS_<FIELD>`, so set `DEFAULT_MODELS_ENDPOINT` and
`DEFAULT_MODELS_MODEL` once for both chat roles, and set `EMBED_*` and `RERANK_*`
yourself: those two are different APIs from chat. An unset `EMBED_ENDPOINT` or
`RERANK_ENDPOINT` takes the shared `DEFAULT_MODELS_ENDPOINT` (by design, so one
server can serve all roles), and every service logs at start, for each role, the
endpoint it uses and which variable supplied it, with a warning when embeddings
or rerank inherit the chat endpoint.

`NVIDIA_API_KEY` is the last fallback for every `*_API_KEY`. If you keep a hosted
`nvapi-` key in the environment and point a role at another server, that key is
sent to the other server; unset it, or give the role its own key.

The chat endpoint is the base URL of an OpenAI-compatible server, ending in
`/v1`. A model name that does not start with `openai/`, `azure/` or `aws/` is
called through NVIDIA's client library, which adds `/v1` to a URL that does not
end in it; set `NVIDIA_APPEND_API_VERSION=false` if your server sits behind a
different path. The rerank endpoint is the full URL of the ranking route, ending in
`/rerank`.

Constraints to check before you pick models:

- **Embedding size.** The vector store creates its embedding column with 2048
  dimensions (the `vector_size` default in `auto_ontology/vdb/postgres.py`), and
  Postgres refuses vectors of any other size. Use an embedding model that returns
  2048-dimension vectors, or one that can be configured to. Many common local
  embedding models return 768 or 1024 and do not fit.
- **One embedding model.** Ingest and query must use the same one. If you change
  it, re-ingest.
- **Embedding request.** Each request also carries `input_type`, `truncate`, and
  `modality` in the body (`auto_ontology/utils/embedding.py`). A server that
  rejects fields it does not know will fail on every request, and there is no
  setting here to omit them. Test your embedding server once with `curl` and
  those three fields before you ingest.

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
invalid reply is lost.

What a lost reply does is the same in both modes. During semantic compilation,
the table it belongs to is not written, the next run retries it, and the run
ends with an error that says how many replies were lost. In `native` mode this
includes a server that ignores `response_format` and returns nothing usable: it
used to make compilation finish with partial output, and now ends with the
error. Elsewhere, for example while answering a question, the call returns no
result and the caller carries on as it does when a model call fails. A reply
lost in a later compilation step, such as table SQL attributes, is not retried
by a new run.

A table whose reply fails every time, because the model cannot follow the
schema, ends every scheduled run with the error and repeats its model calls. Use
a larger model for the `REASONING` role. The default is
`native`.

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
traffic anyway, and confirm that no packet is addressed to a public address.
Docker's built-in resolver answers inside each container, so a packet capture
does not show every name lookup. To see them all, point every service at a
logging DNS resolver that has no upstream, and read its log.

1. Create an isolated network. A Docker network marked `internal` has no route
   out of the host:

   ```yaml
   # docker-compose.isolated.yml
   services:
     dns-sink:
       container_name: dns-sink
       # Built once, while you still have network access (see below).
       build:
         dockerfile_inline: |
           FROM alpine:3.20
           RUN apk add --no-cache dnsmasq
       # No upstream (--no-resolv): every query is logged and none is answered.
       command:
         [
           "dnsmasq",
           "--no-daemon",
           "--log-queries",
           "--log-facility=-",
           "--no-resolv",
           "--no-hosts",
         ]
       healthcheck:
         test: ["CMD-SHELL", "nc -z 127.0.0.1 53"]
         interval: 1s
         timeout: 2s
         retries: 20
       networks:
         default:
           ipv4_address: 172.30.53.53
     # Every other service of the stack uses the sink. Add the MCP server here
     # too if you run it from this file.
     postgres:
       dns: [172.30.53.53]
     pgadmin:
       dns: [172.30.53.53]
     auto-ontology:
       dns: [172.30.53.53]
     ingestion-service:
       dns: [172.30.53.53]
     auto-ontology-migrate:
       dns: [172.30.53.53]
     frontend-migrate:
       dns: [172.30.53.53]
     auto-ontology-frontend:
       dns: [172.30.53.53]

   networks:
     default:
       name: ao-isolated
       internal: true
       ipam:
         config:
           - subnet: 172.30.53.0/24
   ```

   `COMPOSE_FILE` makes every `docker compose` command below use both files;
   export it in each terminal you use. Check the file, then build the sink image while you still have network
   access, and create the containers without starting them:

   ```bash
   export COMPOSE_FILE=docker-compose.yml:docker-compose.isolated.yml
   docker compose config --quiet
   docker compose build dns-sink
   docker compose up --no-start
   ```

   Names of other services still resolve through Docker. A name it does not know
   is passed to the `dns` server, here the sink, which logs it and does not
   answer. The isolated network cannot pull images, so every image must be on
   the machine before the stack starts.

   Put your model servers on the same network, or give the stack a way to reach
   them that stays inside your network. Run them on a host or network with no
   route out; this check does not cover them (see the end of this section). Pull every image before you start; an
   isolated network cannot pull. Published ports may not work on an
   internal network (check on your Docker version), so reach the web app from a container on the same network, or from a
   reverse-proxy container attached to both the internal network and a network of
   your choice, set not to forward its own outbound requests.

2. Start the capture before the containers start, so it sees what they do at
   start. Step 1 created the network and the containers without starting them,
   so the network's bridge interface already exists: capture on it from a
   container on the host network, then start the stack. Any image that ships
   `tcpdump` works.

   ```bash
   BRIDGE=br-$(docker network inspect -f '{{.Id}}' ao-isolated | cut -c1-12)
   docker run -d --name egress-capture --net host \
     --cap-add NET_ADMIN --cap-add NET_RAW <image-with-tcpdump> \
     tcpdump -ni "$BRIDGE" -w /tmp/egress.pcap

   # The sink first, and wait until it answers, so it is listening before any
   # other container looks a name up.
   docker compose start dns-sink
   until [ "$(docker inspect -f '{{.State.Health.Status}}' dns-sink)" = healthy ]; do sleep 1; done
   docker compose start
   ```

   One capture on the bridge covers every container on the network: `auto-ontology`,
   `ingestion-service`, `auto-ontology-frontend`, `pgadmin`, and the MCP server
   container if you run one on the same network. A container started before
   the capture has already made its start-time lookups, such as pgAdmin's and
   FastMCP's update checks, and a clean capture then says nothing about them.
   If you must capture after the start, restart the containers once the capture
   runs. On Docker Desktop the bridge is inside a virtual machine; the
   host-network container above sees it there too.

   A capture that shares one container's network instead (`--net
container:<name>`) needs that container to be running, so it cannot see the
   container's start and ends when the container is recreated.

3. Run a positive control, now that the containers are running. A check that
   cannot see traffic proves nothing. From a container on the isolated network,
   confirm that an outside address fails:

   ```bash
   docker compose exec auto-ontology python -c \
     "import urllib.request as u; u.urlopen('https://example.com', timeout=5)"
   ```

   Read the error. A `urlopen` network error (`URLError`, name resolution
   failure, timeout) is the expected result. An error from `docker compose exec`
   itself, such as `service "auto-ontology" is not running` or `no such service`,
   means the probe did not run and proves nothing: fix that first. On an
   internal network the container also has no default route, and an outside name
   does not resolve. The probe's own attempt may show in the capture and the
   sink's log (a lookup of `example.com`); ignore it when you read them. Then repeat the capture once on a network that
   does have a route and confirm it does show the outside traffic. If it shows
   none, fix the capture before you trust it.

4. Exercise everything that calls a model: run an ingest, run semantic
   compilation (this is the only step that calls the rerank endpoint), open the
   web app, and ask several questions, including a follow-up and one that makes
   a chart.

5. Stop the capture and read it:

   ```bash
   docker stop egress-capture
   docker cp egress-capture:/tmp/egress.pcap .

   # Any IP packet addressed outside the private, loopback and link-local ranges.
   tcpdump -nr egress.pcap 'ip and not (dst net 10.0.0.0/8 or dst net 172.16.0.0/12 or dst net 192.168.0.0/16 or dst net 127.0.0.0/8 or dst net 169.254.0.0/16)'
   tcpdump -nr egress.pcap 'ip6 and not (dst net ::1/128 or dst net fe80::/10 or dst net fc00::/7 or dst net ff00::/8)'

   # DNS that crossed the bridge, over UDP and TCP, and DNS over TLS. This is only
   # what the capture can see; the sink's log below is the record of lookups.
   tcpdump -nr egress.pcap 'port 53 or port 853'
   ```

   Read the sink's log, which holds every lookup the services made, including at
   start:

   ```bash
   docker compose logs dns-sink
   ```

   The address filters should list nothing, and only names inside your network
   should appear in the DNS output. If your model servers use addresses outside
   the ranges above, add them to the filter. TLS handshakes
   also show the server name, which you can list with
   `tcpdump -nr egress.pcap 'tcp port 443'` plus a TLS-aware viewer.

6. Use both records. The capture is the evidence for addresses: a request to a
   literal IP address makes no DNS query, so DNS logs alone cannot show that
   nothing left. The sink's log is the evidence for names, because the built-in
   resolver answers or drops some lookups inside the container, where a bridge
   capture does not see them.

Also check the start-time lookups. pgAdmin and FastMCP check for new versions
unless told not to: the Compose file and Helm chart set
`PGADMIN_CONFIG_UPGRADE_CHECK_ENABLED=False`, and the MCP image sets
`FASTMCP_CHECK_FOR_UPDATES=off` (set it yourself when you run the MCP server
outside that image). A lookup for `pypi.org` or `pgadmin.org` in the sink's log means the
setting is missing. This check holds only when the sink was listening before the
containers started, as in step 2. Also check that no tracing service is on: `LANGCHAIN_TRACING_V2` or
`LANGSMITH_TRACING` would send prompts to a hosted tracing service.

What this proves: during the capture, no packet from the containers on that
network was addressed outside it, and every name they looked up is in the sink's
log. DNS names are covered only by that log, not by the capture. The conclusion
covers the Auto Ontology containers only. A model server that runs outside this
compose project, or that is also attached to a second network, is not on the
sink and its traffic on the other network is not on the captured bridge: it
needs its own egress check, by the same method (its own DNS sink, and a capture
on each of its networks). What it does not cover: traffic from containers you did not capture, paths you
did not exercise, and behavior after an upgrade. Image pulls and package installs
happen before the run, so they are not covered either.
