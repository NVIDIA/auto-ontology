# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rules-first PII detection with a configured LLM fallback."""

import json
import logging
import os
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Lock
from typing import Any, Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
)

from auto_ontology.pii_detection.models import ColumnInput, PiiDecision, PiiStatus
from auto_ontology.pii_detection.rules import evaluate_rules
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)

logger = logging.getLogger(__name__)

PII_LLM_MAX_WORKERS = int(os.environ.get("PII_LLM_MAX_WORKERS", "6"))
PII_LLM_BATCH_SIZE = int(os.environ.get("PII_LLM_BATCH_SIZE", "20"))

SYSTEM_PROMPT = """\
You classify database columns for personally identifiable information (PII).
Use the column name, table name, and description together.
PII is information that identifies a person directly or can identify them when combined
with other data. Do not classify business, product, or aggregate information as PII.
If context is insufficient or you are unsure whether the column is PII, classify it as
"pii". This is a conservative policy: uncertainty must be treated as PII, not "review".
Always return status, category, confidence, and a short reason.
Never include hidden reasoning."""

BATCH_SYSTEM_PROMPT = """\
You classify database columns for personally identifiable information (PII).
You are given a JSON object containing a list of columns and their metadata.
Use each column's name, table name, description, and any sibling columns from the same
table together as context.
PII is information that identifies a person directly or can identify them when combined
with other data. Do not classify business, product, or aggregate information as PII.
If context is insufficient or you are unsure whether a column is PII, classify it as
"pii". This is a conservative policy: uncertainty must be treated as PII, not "review".
Return one result per input column, echoing its exact integer index (0..N-1), with
status, category, confidence, and a short reason.
Never include hidden reasoning."""


class PiiBackend(Protocol):
    """A secondary classifier used when deterministic rules cannot decide."""

    def classify(self, column: ColumnInput) -> PiiDecision: ...


@runtime_checkable
class BatchPiiBackend(PiiBackend, Protocol):
    """Optional backend interface that classifies a batch of columns at once."""

    def classify_batch(self, columns: Sequence[ColumnInput]) -> list[PiiDecision]: ...


class _PiiResponse(BaseModel):
    """Strict structured output expected from the configured project LLM."""

    model_config = ConfigDict(extra="forbid")

    status: PiiStatus = Field(description="pii, not_pii, or review")
    category: str | None = Field(
        default=None, description="Short snake_case PII category, or null"
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Confidence from 0 to 1"
    )
    reason: str = Field(default="", description="One short explanation")

    @field_validator("reason")
    @classmethod
    def _strip_reason(cls, value: str) -> str:
        return value.strip()


class _PiiBatchItem(_PiiResponse):
    """One column classification inside a batch response, keyed by input index."""

    index: StrictInt = Field(ge=0, description="Zero-based index of the input column")


class _PiiBatchResponse(BaseModel):
    """Strict structured output for classifying a batch of columns in one call."""

    model_config = ConfigDict(extra="forbid")

    results: list[_PiiBatchItem] = Field(
        description="One classification per input column, keyed by index"
    )

    @field_validator("results", mode="before")
    @classmethod
    def _validate_items_independently(cls, value: Any) -> Any:
        """Validate batch entries independently so malformed items keep valid siblings."""

        if not isinstance(value, (list, tuple)) or not value:
            return value

        valid: list[_PiiBatchItem] = []
        dropped = 0
        for entry in value:
            if isinstance(entry, _PiiBatchItem):
                valid.append(entry)
                continue
            try:
                valid.append(_PiiBatchItem.model_validate(entry))
            except ValidationError:
                dropped += 1

        if not valid:
            return value
        if dropped:
            logger.warning(
                "PII batch response contained %d malformed item(s); "
                "preserving %d valid item(s)",
                dropped,
                len(valid),
            )
        return valid


def _no_backend_decision() -> PiiDecision:
    return PiiDecision(
        status=PiiStatus.REVIEW,
        category=None,
        confidence=0.0,
        reason="No deterministic rule matched and no classifier is configured.",
        source="fallback",
    )


def _fallback_decision(error: Exception) -> PiiDecision:
    return PiiDecision(
        status=PiiStatus.REVIEW,
        category=None,
        confidence=0.0,
        reason=f"Classifier failed: {type(error).__name__}.",
        source="fallback",
    )


def _to_llm_decision(response: _PiiResponse) -> PiiDecision:
    """Normalize an LLM response into a conservative :class:`PiiDecision`."""

    category = response.category
    status = response.status
    confidence = response.confidence
    if status is PiiStatus.REVIEW:
        status = PiiStatus.PII
        confidence = 1.0
    if status is PiiStatus.PII and not category:
        category = "other"

    return PiiDecision(
        status=status,
        category=category,
        confidence=confidence,
        reason=response.reason or f"LLM classified the column as {status.value}.",
        source="llm",
    )


def _build_batch_payload(columns: Sequence[ColumnInput]) -> dict[str, Any]:
    """Serialize a batch of columns as metadata-only JSON with stable indices."""

    table_names = {column.table_name for column in columns}
    if len(table_names) == 1:
        table_name = next(iter(table_names))
        return {
            "table_name": table_name,
            "columns": [
                {
                    "index": index,
                    "column_name": column.column_name,
                    "description": column.description,
                }
                for index, column in enumerate(columns)
            ],
        }
    return {
        "columns": [
            {
                "index": index,
                "column_name": column.column_name,
                "table_name": column.table_name,
                "description": column.description,
            }
            for index, column in enumerate(columns)
        ]
    }


def _group_batches_by_table(
    columns: Sequence[ColumnInput], batch_size: int
) -> list[list[ColumnInput]]:
    """Group columns by ``table_name`` and chunk each table into ``batch_size``."""

    grouped: dict[str | None, list[ColumnInput]] = {}
    for column in columns:
        grouped.setdefault(column.table_name, []).append(column)

    batches: list[list[ColumnInput]] = []
    for table_columns in grouped.values():
        for offset in range(0, len(table_columns), batch_size):
            batches.append(table_columns[offset : offset + batch_size])
    return batches


class LlmPiiClassifier:
    """Classify uncertain columns with the standard project LLM utilities."""

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        self._llm = llm
        self._llm_lock = Lock()

    def _get_llm(self) -> BaseChatModel:
        """Create the shared client once when concurrent classifications begin."""

        if self._llm is None:
            with self._llm_lock:
                if self._llm is None:
                    self._llm = get_llm_client(temperature=0.0, max_tokens=4096)
        return self._llm

    def classify(self, column: ColumnInput) -> PiiDecision:
        """Classify one column using metadata only, never sampled values."""

        payload = {
            "column_name": column.column_name,
            "table_name": column.table_name,
            "description": column.description,
        }
        response = invoke_with_structured_output(
            self._get_llm(),
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload)),
            ],
            _PiiResponse,
        )
        if response is None:
            raise RuntimeError("PII classifier returned no valid response")

        return _to_llm_decision(response)

    def classify_batch(self, columns: Sequence[ColumnInput]) -> list[PiiDecision]:
        """Classify a batch of columns in one LLM call with per-column fallback."""

        items = list(columns)
        if not items:
            return []

        decisions: dict[int, PiiDecision] = {}
        try:
            response = invoke_with_structured_output(
                self._get_llm(),
                [
                    SystemMessage(content=BATCH_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(_build_batch_payload(items))),
                ],
                _PiiBatchResponse,
            )
        except Exception:
            logger.warning(
                "PII batch LLM call failed for %d column(s); "
                "falling back to per-column classification",
                len(items),
                exc_info=True,
            )
            response = None

        if isinstance(response, _PiiBatchResponse):
            seen: set[int] = set()
            duplicates: set[int] = set()
            for item in response.results:
                if (
                    isinstance(item.index, int)
                    and not isinstance(item.index, bool)
                    and 0 <= item.index < len(items)
                ):
                    if item.index in seen:
                        duplicates.add(item.index)
                        decisions.pop(item.index, None)
                    elif item.index not in duplicates:
                        seen.add(item.index)
                        decisions[item.index] = _to_llm_decision(item)
            if duplicates:
                logger.warning(
                    "PII batch response had duplicate index(es) %s; "
                    "falling back to per-column classification for those columns",
                    sorted(duplicates),
                )
        elif response is not None:
            logger.warning(
                "PII batch classifier returned unexpected payload type %s; "
                "falling back to per-column classification",
                type(response).__name__,
            )

        missing = [idx for idx in range(len(items)) if idx not in decisions]
        if missing:
            if isinstance(response, _PiiBatchResponse):
                logger.warning(
                    "PII batch response omitted %d of %d column(s); "
                    "falling back to per-column classification for missing columns",
                    len(missing),
                    len(items),
                )
            for idx in missing:
                column = items[idx]
                try:
                    decisions[idx] = self.classify(column)
                except Exception as error:
                    logger.exception(
                        "PII classifier failed for column %s", column.column_name
                    )
                    decisions[idx] = _fallback_decision(error)

        return [decisions[idx] for idx in range(len(items))]


class PiiDetector:
    """Classify columns deterministically before consulting an LLM backend."""

    def __init__(
        self,
        backend: PiiBackend | None = None,
        *,
        max_workers: int = PII_LLM_MAX_WORKERS,
        batch_size: int | None = None,
    ) -> None:
        resolved_batch_size = PII_LLM_BATCH_SIZE if batch_size is None else batch_size
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if resolved_batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._backend = backend
        self._max_workers = max_workers
        self._batch_size = resolved_batch_size

    def _classify_single(self, column: ColumnInput) -> PiiDecision:
        """Classify one undecided column without allowing backend errors to escape."""

        if self._backend is None:
            return _no_backend_decision()
        try:
            return self._backend.classify(column)
        except Exception as error:
            logger.exception("PII classifier failed for column %s", column.column_name)
            return _fallback_decision(error)

    def _classify_batch(
        self, backend: BatchPiiBackend, batch: list[ColumnInput]
    ) -> list[PiiDecision]:
        """Classify one table chunk via ``classify_batch`` with per-column fallback."""

        if not batch:
            return []
        if len(batch) == 1:
            return [self._classify_single(batch[0])]
        try:
            decisions = backend.classify_batch(batch)
        except Exception:
            logger.warning(
                "PII batch classification failed for %d column(s); "
                "falling back to per-column classification",
                len(batch),
                exc_info=True,
            )
            return [self._classify_single(column) for column in batch]

        if (
            not isinstance(decisions, Sequence)
            or isinstance(decisions, (str, bytes, bytearray, memoryview))
            or len(decisions) != len(batch)
        ):
            logger.warning(
                "PII batch classifier returned malformed result for %d column(s); "
                "falling back to per-column classification",
                len(batch),
            )
            return [self._classify_single(column) for column in batch]

        resolved = list(decisions)
        invalid_indices = [
            idx
            for idx, decision in enumerate(resolved)
            if not isinstance(decision, PiiDecision)
        ]
        if invalid_indices:
            logger.warning(
                "PII batch classifier returned %d malformed decision(s) for %d column(s); "
                "falling back to per-column classification for invalid positions",
                len(invalid_indices),
                len(batch),
            )
            for idx in invalid_indices:
                resolved[idx] = self._classify_single(batch[idx])
        return resolved

    def detect(self, column: ColumnInput) -> PiiDecision:
        """Classify one column without allowing backend failures to escape."""

        rule_decision = evaluate_rules(column)
        if rule_decision is not None:
            return rule_decision
        return self._classify_single(column)

    def detect_many(
        self, columns: Iterable[ColumnInput]
    ) -> list[tuple[ColumnInput, PiiDecision]]:
        """Classify columns while deduplicating identical metadata.

        Deterministic rules run synchronously across all unique columns first.
        Only undecided columns are sent to the backend. When the backend
        implements :class:`BatchPiiBackend`, undecided columns are grouped by
        ``table_name`` and chunked into batches of ``batch_size``.
        """

        requested = list(columns)
        unique = list(dict.fromkeys(requested))
        if not unique:
            return []

        cache: dict[ColumnInput, PiiDecision] = {}
        undecided: list[ColumnInput] = []
        for column in unique:
            rule_decision = evaluate_rules(column)
            if rule_decision is not None:
                cache[column] = rule_decision
            else:
                undecided.append(column)

        if undecided:
            if self._backend is None:
                fallback = _no_backend_decision()
                for column in undecided:
                    cache[column] = fallback
            elif isinstance(self._backend, BatchPiiBackend):
                backend = self._backend
                batches = _group_batches_by_table(undecided, self._batch_size)
                if self._max_workers == 1 or len(batches) == 1:
                    batch_results = [
                        self._classify_batch(backend, batch) for batch in batches
                    ]
                else:
                    workers = min(self._max_workers, len(batches))
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        classify_chunk = partial(self._classify_batch, backend)
                        batch_results = list(pool.map(classify_chunk, batches))
                for batch, decisions in zip(batches, batch_results, strict=True):
                    for column, decision in zip(batch, decisions, strict=True):
                        cache[column] = decision
            elif self._max_workers == 1 or len(undecided) == 1:
                for column in undecided:
                    cache[column] = self._classify_single(column)
            else:
                workers = min(self._max_workers, len(undecided))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    decisions = list(pool.map(self._classify_single, undecided))
                for column, decision in zip(undecided, decisions, strict=True):
                    cache[column] = decision

        return [(column, cache[column]) for column in requested]
