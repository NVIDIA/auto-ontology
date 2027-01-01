# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ingestion service.

Serves a FastAPI app exposing ingest and delete-ingest endpoints, and runs its
background jobs via the app lifespan:

* :class:`DataScheduler` — data ingestion, triggerable via ``POST /ingest``.
* :class:`SemanticScheduler` — semantic compilation over the catalog that
  :class:`DataScheduler` writes to the store, triggerable via
  ``POST /semantic/compile``. Its first pass waits for
  :class:`DataScheduler`'s first pass to finish (see ``semantic_scheduler.py``)
  so the two, which both start at the same moment on boot, can't race.
* :class:`ConversationGraphScheduler` — builds the graphs of uploaded
  conversations, one at a time, triggerable via
  ``POST /conversations/graph/build``.
* :class:`DocumentWorker` — parses, chunks and embeds uploaded documents. One
  takes the pdf files and one the others, each a file at a time. Not a scheduler:
  the API server hands each file over through ``POST /documents``, which wakes it.
* :class:`AppChatMemoryScheduler` — remembers the app's quiet chats and
  forgets deleted ones, when ``app_conversation_enabled`` is on. Runs every
  10 minutes and after every :class:`DataScheduler` pass.
* :class:`SlackSyncScheduler` — reads the Slack channels chosen in Settings and
  remembers them, when ``slack_conversation_enabled`` is on. Runs every 30
  minutes, and on demand through ``POST /slack/sync``.

Each scheduler runs once at startup, then every 24h measured from the previous run —
independent of how long each run takes. Connections are reloaded from the
catalog on every pass so newly added ones are picked up without restarting.

Usage::

    uv run --no-sync python -m auto_ontology.ingestion_service
"""

from __future__ import annotations

import logging
import os
import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from auto_ontology.env import load_env

load_env()

from auto_ontology.dal.schema_version import require_current_schema  # noqa: E402
from auto_ontology.infra.feature_flags import is_flag_enabled  # noqa: E402
from auto_ontology.ingestion_service.app_chat_memory_scheduler import (  # noqa: E402
    AppChatMemoryScheduler,
)
from auto_ontology.ingestion_service.conversation_graph_scheduler import (  # noqa: E402
    ConversationGraphScheduler,
)
from auto_ontology.ingestion_service.data_scheduler import DataScheduler  # noqa: E402
from auto_ontology.ingestion_service.document_worker import (  # noqa: E402
    document_workers,
)
from auto_ontology.infra.gateway_auth import (  # noqa: E402
    GatewayAuthMiddleware,
    require_gateway_secret,
)
from auto_ontology.ingestion_service.router import router  # noqa: E402
from auto_ontology.ingestion_service.semantic_scheduler import SemanticScheduler  # noqa: E402
from auto_ontology.ingestion_service.slack_sync_scheduler import (  # noqa: E402
    SlackSyncScheduler,
)
from auto_ontology.version import get_app_version  # noqa: E402
from auto_ontology.vdb.postgres import dispose_engine  # noqa: E402

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Same gate as the API server: this service writes the catalog, so against a
    # schema it does not expect every ingest fails partway through instead of
    # not starting. Worse here than there, because a scheduler runs unattended —
    # nobody is watching a request come back 500, so the failure surfaces as an
    # empty catalog hours later.
    require_current_schema()
    require_gateway_secret()

    # uvicorn owns SIGINT/SIGTERM; each scheduler exposes a stop() that unwinds
    # its in-flight wait promptly on shutdown. Schedulers are stored on
    # app.state so the router can trigger them on demand.
    # Always on: it only builds what an upload asked for. A build the previous
    # process died during is taken back once its lease lapses, not at startup
    # (see conversation_graph_scheduler.py).
    conversation_graph_scheduler = ConversationGraphScheduler()
    app.state.conversation_graph_scheduler = conversation_graph_scheduler
    # Always on, for the same reason.
    documents = document_workers()
    app.state.document_workers = documents
    # Always started, and idle while its flag is off: it reads the flag on
    # every pass, so turning it on needs no restart. Each ingest also runs it.
    app_chat_memory_scheduler = AppChatMemoryScheduler(
        on_remembered=conversation_graph_scheduler.trigger
    )
    # Idle while its flag is off, as the one above is, and read on every pass.
    slack_sync_scheduler = SlackSyncScheduler(
        on_remembered=conversation_graph_scheduler.trigger
    )
    app.state.slack_sync_scheduler = slack_sync_scheduler
    data_scheduler = DataScheduler(on_finished=app_chat_memory_scheduler.trigger)
    # Waits for the ingest scheduler's first pass before compiling (see
    # semantic_scheduler.py) so the two starting at the same moment on boot
    # can't race — otherwise the very first compile could run against a
    # catalog that ingest hasn't written yet.
    semantic_scheduler = SemanticScheduler(depends_on=data_scheduler)
    app.state.data_scheduler = data_scheduler
    app.state.semantic_scheduler = semantic_scheduler

    data_scheduler.start()
    conversation_graph_scheduler.start()
    for document_worker in documents:
        document_worker.start()
    app_chat_memory_scheduler.start()
    slack_sync_scheduler.start()
    # Only start semantic compilation if it's enabled in settings. When a user
    # enables it later, the POST /semantic/compile trigger starts the scheduler
    # on demand, so no restart is needed.
    if is_flag_enabled("semantic_compilation_enabled"):
        semantic_scheduler.start()
        logger.info("semantic: compilation enabled; scheduler started")
    else:
        logger.info(
            "semantic: compilation disabled; scheduler idle "
            "(enable it in Settings → Management)"
        )
    try:
        yield
    finally:
        await data_scheduler.stop()
        await semantic_scheduler.stop()
        await app_chat_memory_scheduler.stop()
        await slack_sync_scheduler.stop()
        await conversation_graph_scheduler.stop()
        for document_worker in documents:
            await document_worker.stop()
        await asyncio.to_thread(dispose_engine)
        logger.info("ingestion_service: shutting down")


app = FastAPI(title="Auto Ontology Ingestion Service", lifespan=lifespan)
# Its endpoints start ingests, deletes and resets, so only the API server may
# call them. The probes stay open.
app.add_middleware(GatewayAuthMiddleware, exempt_paths=("/health", "/health/live"))
app.include_router(router)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Starting Auto Ontology Ingestion Service — app version %s", get_app_version()
    )
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("INGESTION_PORT", "3002")),
        log_config=None,
    )
    graphs = getattr(app.state, "conversation_graph_scheduler", None)
    documents = getattr(app.state, "document_workers", ())
    builds = graphs.builds_running if graphs is not None else 0
    processing = sum(worker.processing for worker in documents)
    if builds or processing:
        # The interpreter joins every thread before it exits, a build's and its
        # pool's alike, which would hold the restart for the rest of the build.
        # Its lease lapses once this process is gone, and the next one builds it
        # again. A document being processed is the same.
        logger.info(
            "ingestion_service: exiting without %d graph build(s) and %d document(s) "
            "in flight",
            builds,
            processing,
        )
        logging.shutdown()
        os._exit(0)


if __name__ == "__main__":
    main()
