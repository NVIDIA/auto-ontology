# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, scoped Hologres query templates. Never log query text or parse errors."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.tokens import TokenType as Token

if TYPE_CHECKING:
    from auto_ontology.connectors.hologres import HologresDatabase

logger = logging.getLogger(__name__)
_LIMIT = 500
_DIALECT = sqlglot.Dialect.get_or_raise("postgres")
_VALUES = {kind for kind in Token if kind.name.endswith("STRING")} | {
    Token.NUMBER,
    Token.BIGNUM,
    Token.TRUE,
    Token.FALSE,
}


def _template(raw: str, allowed: set[tuple[str, str]], database: str) -> str | None:
    # Rebuild from token spans. Comments live outside the spans. Replace
    # values before parsing so parser diagnostics cannot expose them.
    if not raw or len(raw) >= 51200:
        return None
    try:
        tokens = _DIALECT.tokenize(raw)
        if not tokens or tokens[0].token_type not in {Token.SELECT, Token.WITH}:
            return None
        pieces = []
        for token in tokens:
            piece = raw[token.start : token.end + 1]
            if token.token_type in _VALUES:
                piece = "%s"
            elif "'" in piece or "--" in piece or "/*" in piece:
                return None
            pieces.append(piece)
        trees = sqlglot.parse(" ".join(pieces), read="postgres")
        if (
            len(trees) != 1
            or not isinstance(tree := trees[0], exp.Query)
            or tree.find(exp.DML, exp.DDL, exp.Into, exp.Lock)
        ):
            return None
        # Fold unquoted names before resolving tables, aliases and CTEs.
        normalize_identifiers(tree, dialect="postgres")
        seen = False
        for scope in traverse_scope(tree):
            for source in scope.sources.values():
                if not isinstance(source, exp.Table):
                    continue
                if not isinstance(source.this, exp.Identifier) or (
                    source.catalog and source.catalog != database
                ):
                    return None
                schema = source.db
                if not schema:
                    matches = [s for s, t in allowed if t == source.name]
                    if len(matches) != 1:
                        return None
                    schema = matches[0]
                    source.set("db", exp.to_identifier(schema, quoted=True))
                if (schema, source.name) not in allowed:
                    return None
                seen = True
        if not seen:
            return None
        rendered = tree.sql(
            dialect="postgres",
            comments=False,
            unsupported_level=sqlglot.ErrorLevel.RAISE,
        )
        if any(
            t.token_type in _VALUES or t.comments for t in _DIALECT.tokenize(rendered)
        ):
            return None
        return rendered
    except Exception:
        # Parser exceptions may contain the original string or a fragment.
        logger.debug("Failed to parse Hologres query sample")
        return None


def templates(
    rows: pd.DataFrame,
    allowed: set[tuple[str, str]],
    database: str,
    limit: int = _LIMIT,
) -> pd.DataFrame:
    ranked = {}
    skipped = 0
    for row in rows.itertuples(index=False):
        template = _template(row.sample, allowed, database)
        if not template:
            skipped += 1
            continue
        # With no digest the masked structure is the grouping key.
        count, latest, tie = ranked.get(
            template, (0, row.end_time, row.fingerprint or template)
        )
        ranked[template] = count + int(row.frequency), max(latest, row.end_time), tie
    if skipped:
        logger.info("Skipped %d invalid or out-of-scope Hologres samples", skipped)
    ordered = sorted(
        ranked, key=lambda k: (-ranked[k][0], -ranked[k][1].timestamp(), ranked[k][2])
    )
    return pd.DataFrame(
        [(ranked[k][1], k) for k in ordered[:limit]], columns=["end_time", "query_text"]
    )


# Bound the number of representative rows crossing the wire, leaving space
# to replace malformed and duplicate samples in the first batch.
_RANKED = """
    SELECT NULLIF(digest,'') AS fingerprint, MIN(query) AS sample,
           SUM(calls) AS frequency,
           MAX(query_start + duration * INTERVAL '1 millisecond') AS end_time
    FROM hologres.hg_query_log
    WHERE datname=current_database()
      AND query_start + duration * INTERVAL '1 millisecond'
          BETWEEN now() - %s * INTERVAL '1 hour' AND now()
      AND status='SUCCESS' AND command_tag='SELECT'
      AND COALESCE(application_name,'') <> 'auto-ontology-hologres'
      AND array_length(table_read,1) > 0 AND table_read <@ %s::text[]
      AND length(query) < 51200
      {application}
    GROUP BY NULLIF(digest,''), CASE WHEN NULLIF(digest,'') IS NULL THEN query END
    ORDER BY frequency DESC, end_time DESC, fingerprint, sample
    LIMIT 1000
"""


def read_history(
    db: HologresDatabase, hours: int, application: str | None = None
) -> pd.DataFrame:
    import psycopg

    empty = pd.DataFrame(columns=["end_time", "query_text"])
    if not db.include_query_history or hours <= 0:
        return empty
    allowed = {
        (s, t)
        for s, t in db.get_tables()[["table_schema", "table_name"]].itertuples(
            index=False, name=None
        )
        if not db.table_filter or db.table_filter.keep(t)
    }
    if not allowed:
        return empty
    params = [hours, sorted(f"{s}.{t}" for s, t in allowed)]
    predicate = ""
    if application is not None:
        params.append(application)
        predicate = "AND application_name=%s"
    try:
        rows = db._query(_RANKED.format(application=predicate), params)
        if rows.empty:
            logger.info("No Hologres query history in scope")
            return empty
        return templates(rows, allowed, db.database_name)
    except psycopg.errors.InsufficientPrivilege:
        logger.warning("Permission denied for Hologres query history")
    except Exception:
        logger.warning("Could not read Hologres query history")
    return empty
