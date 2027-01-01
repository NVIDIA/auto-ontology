# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Sequence
from threading import Barrier

import pytest
from pydantic import ValidationError

from auto_ontology.pii_detection import (
    ColumnInput,
    LlmPiiClassifier,
    PiiDecision,
    PiiDetector,
    PiiStatus,
)
from auto_ontology.pii_detection import detector as detector_module
from auto_ontology.pii_detection.rules import evaluate_rules


class StubBackend:
    def __init__(self) -> None:
        self.calls = 0

    def classify(self, column: ColumnInput) -> PiiDecision:
        self.calls += 1
        return PiiDecision(
            status=PiiStatus.NOT_PII,
            category=None,
            confidence=0.8,
            reason="Stub classification.",
            source="stub",
        )


def test_direct_identifier_is_auto_tagged() -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name="customer_email_address", table_name="customers")
    )

    assert decision.status is PiiStatus.PII
    assert decision.category == "email_address"
    assert decision.should_auto_tag()


@pytest.mark.parametrize(
    ("column_name", "category"),
    [
        ("email", "email_address"),
        ("email_address", "email_address"),
        ("ssn", "government_id"),
        ("mobile", "phone_number"),
        ("phone", "phone_number"),
        ("password", "credential"),
        ("user_email", "email_address"),
        ("work_email", "email_address"),
        ("personal_email", "email_address"),
        ("home_phone", "phone_number"),
        ("cell_phone", "phone_number"),
        ("customer_ssn", "government_id"),
    ],
)
def test_direct_rules_still_match_the_field_itself(
    column_name: str, category: str
) -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name=column_name, table_name="events")
    )

    assert decision.status is PiiStatus.PII
    assert decision.category == category
    assert decision.source == "rules"


@pytest.mark.parametrize(
    "column_name",
    [
        "email_domain",
        "email_sent_at",
        "ssn_hash",
        "mobile_app_version",
        "password_reset_token",
        "no_email",
        "has_email",
        "is_mobile",
        "no_ssn",
        "email_address_hash",
        "phone_number_id",
        "cell_email",
        "has_first_name",
        "no_last_name",
        "first_name_hash",
        "no_address",
        "wallet_address",
        "contract_address",
        "has_age",
        "average_age",
        "gender_id",
        "has_salary",
        "salary_hash",
        "credit_score_model",
        "no_customer_id",
        "customer_id_hash",
    ],
)
def test_rules_do_not_match_qualified_lookalikes(column_name: str) -> None:
    """Rules must match the whole column name, not a suffix or subphrase.

    ``email_sent_at`` is a timestamp, ``no_email`` / ``has_first_name`` are
    flags, and ``email_address_hash`` / ``customer_id_hash`` are derived.
    Without a backend that becomes review, not ``not_pii`` -- an LLM can
    still decide.
    """
    column = ColumnInput(column_name=column_name, table_name="customers")

    assert evaluate_rules(column) is None

    decision = PiiDetector().detect(column)
    assert decision.status is PiiStatus.REVIEW
    assert decision.source == "fallback"


@pytest.mark.parametrize(
    ("column_name", "table_name", "category"),
    [
        ("emailaddress", "people", "email_address"),
        ("phonenumber", "customers", "phone_number"),
        ("fullname", "people", "person_name"),
        ("preferredname", "people", "person_name"),
        ("postaladdressline1", "customers", "postal_address"),
        ("home_address", "customers", "postal_address"),
        ("mailing_address", "customers", "postal_address"),
        ("customerid", "customers", "identifier"),
        ("id", "customers", "identifier"),
        ("customer_id", "customers", "identifier"),
        ("employee_id", "employees", "identifier"),
    ],
)
def test_compact_sql_identifiers_match_rules(
    column_name: str, table_name: str, category: str
) -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name=column_name, table_name=table_name)
    )

    assert decision.status is PiiStatus.PII
    assert decision.category == category
    assert decision.source == "rules"


def test_compact_id_suffix_does_not_match_unrelated_word() -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name="paid", table_name="customers")
    )

    assert decision.status is PiiStatus.REVIEW


@pytest.mark.parametrize(
    "column_name",
    ["store_id", "country_id", "last_update_id"],
)
def test_unqualified_id_suffix_is_not_a_person_identifier(column_name: str) -> None:
    """Bare ``id`` used to match any ``*_id`` on a person table and auto-tag it.

    The identifier rule must stay silent: ``last_update_id`` is an audit FK,
    not a person identifier. Without a backend that becomes review, not
    ``not_pii`` -- an LLM can still decide.
    """
    column = ColumnInput(column_name=column_name, table_name="customers")

    assert evaluate_rules(column) is None

    decision = PiiDetector().detect(column)
    assert decision.status is PiiStatus.REVIEW
    assert decision.source == "fallback"


@pytest.mark.parametrize(
    ("column_name", "category"),
    [
        ("full_name", "person_name"),
        ("first_name", "person_name"),
        ("address", "postal_address"),
        ("age", "personal_attribute"),
        ("gender", "personal_attribute"),
        ("salary", "financial"),
    ],
)
def test_conditional_rules_match_the_field_on_person_tables(
    column_name: str, category: str
) -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name=column_name, table_name="employees")
    )

    assert decision.status is PiiStatus.PII
    assert decision.category == category
    assert decision.source == "rules"


@pytest.mark.parametrize("table_name", ["customer_orders", "user_sessions"])
def test_person_token_in_table_name_is_not_enough(table_name: str) -> None:
    """``customer_orders`` contains customer but is not a person table."""
    column = ColumnInput(column_name="address", table_name=table_name)

    assert evaluate_rules(column) is None
    assert PiiDetector().detect(column).status is PiiStatus.REVIEW


def test_exact_name_on_a_person_table_is_pii() -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name="name", table_name="customers")
    )

    assert decision.status is PiiStatus.PII
    assert decision.category == "person_name"
    assert decision.source == "rules"


@pytest.mark.parametrize(
    "column_name",
    ["username", "filename", "category_name", "company_name"],
)
def test_generic_name_suffix_is_not_a_person_name(column_name: str) -> None:
    """Bare ``name`` used to match any column ending in name on a person table.

    The person-name rule must stay silent: ``filename`` is not a person name.
    Without a backend that becomes review, not ``not_pii`` -- an LLM can still
    decide.
    """
    column = ColumnInput(column_name=column_name, table_name="customers")

    assert evaluate_rules(column) is None

    decision = PiiDetector().detect(column)
    assert decision.status is PiiStatus.REVIEW
    assert decision.source == "fallback"


def test_product_name_is_not_pii() -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name="product_name", table_name="products")
    )

    assert decision.status is PiiStatus.NOT_PII


@pytest.mark.parametrize(
    "column_name",
    ["productname", "buyinggroupname", "cityname", "customercategoryname"],
)
def test_compact_business_name_is_not_pii(column_name: str) -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name=column_name, table_name="customers")
    )

    assert decision.status is PiiStatus.NOT_PII


def test_uncertain_column_requires_review_without_backend() -> None:
    decision = PiiDetector().detect(
        ColumnInput(column_name="external_reference", table_name="events")
    )

    assert decision.status is PiiStatus.REVIEW


def test_uncertain_column_uses_backend() -> None:
    backend = StubBackend()
    decision = PiiDetector(backend).detect(
        ColumnInput(column_name="external_reference", table_name="events")
    )

    assert decision.source == "stub"
    assert backend.calls == 1


def test_backend_failure_becomes_review() -> None:
    class FailingBackend:
        def classify(self, column: ColumnInput) -> PiiDecision:
            raise RuntimeError("unavailable")

    decision = PiiDetector(FailingBackend()).detect(
        ColumnInput(column_name="external_reference", table_name="events")
    )

    assert decision.status is PiiStatus.REVIEW
    assert decision.source == "fallback"


def test_batch_deduplicates_identical_requests() -> None:
    backend = StubBackend()
    column = ColumnInput(column_name="external_reference", table_name="events")

    results = PiiDetector(backend).detect_many([column, column])

    assert len(results) == 2
    assert backend.calls == 1


def test_empty_batch_returns_no_decisions() -> None:
    assert PiiDetector(StubBackend()).detect_many([]) == []


def test_batch_classifies_distinct_columns_concurrently() -> None:
    barrier = Barrier(3)

    class ConcurrentBackend:
        def classify(self, column: ColumnInput) -> PiiDecision:
            barrier.wait(timeout=2)
            return PiiDecision(
                status=PiiStatus.NOT_PII,
                category=None,
                confidence=0.8,
                reason=column.column_name,
                source="stub",
            )

    columns = [
        ColumnInput(column_name=f"external_reference_{index}", table_name="events")
        for index in range(3)
    ]
    results = PiiDetector(ConcurrentBackend(), max_workers=3).detect_many(columns)

    assert [column for column, _ in results] == columns


def test_llm_classifier_uses_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def invoke(_llm: object, messages: list, schema: type) -> object:
        assert "reference" in str(messages[-1].content)
        return schema.model_validate(
            {
                "status": "pii",
                "category": "identifier",
                "confidence": 0.93,
                "reason": "Identifies a customer.",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    backend = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]
    decision = backend.classify(ColumnInput(column_name="reference"))

    assert decision.status is PiiStatus.PII
    assert decision.should_auto_tag()


def test_llm_classifier_accepts_missing_optional_explanation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def invoke(_llm: object, _messages: list, schema: type) -> object:
        return schema.model_validate({"status": "not_pii", "confidence": 0.78})

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decision = classifier.classify(ColumnInput(column_name="cityname"))

    assert decision.status is PiiStatus.NOT_PII
    assert decision.confidence == 0.78
    assert decision.reason == "LLM classified the column as not_pii."


def test_llm_uncertainty_is_conservatively_treated_as_pii(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def invoke(_llm: object, _messages: list, schema: type) -> object:
        return schema.model_validate(
            {
                "status": "review",
                "confidence": 0.2,
                "reason": "The available metadata is ambiguous.",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decision = classifier.classify(ColumnInput(column_name="id", table_name="case"))

    assert decision.status is PiiStatus.PII
    assert decision.confidence == 1.0
    assert decision.should_auto_tag()


def test_llm_classify_batch_maps_out_of_order_indices_conservatively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        calls.append(payload)
        return schema.model_validate(
            {
                "results": [
                    {
                        "index": 2,
                        "status": "pii",
                        "category": "identifier",
                        "confidence": 0.94,
                        "reason": "  Identifies a customer.  ",
                    },
                    {
                        "index": 0,
                        "status": "not_pii",
                        "confidence": 0.85,
                        "reason": "Status flag.",
                    },
                    {
                        "index": 1,
                        "status": "review",
                        "confidence": 0.3,
                    },
                ]
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]
    columns = [
        ColumnInput(column_name="status", table_name="customers", description="State"),
        ColumnInput(column_name="note", table_name="customers"),
        ColumnInput(column_name="code", table_name="customers", description="Ref code"),
    ]

    decisions = classifier.classify_batch(columns)

    assert len(calls) == 1
    assert calls[0] == {
        "table_name": "customers",
        "columns": [
            {"index": 0, "column_name": "status", "description": "State"},
            {"index": 1, "column_name": "note", "description": None},
            {"index": 2, "column_name": "code", "description": "Ref code"},
        ],
    }
    assert decisions[0].status is PiiStatus.NOT_PII
    assert decisions[0].confidence == 0.85
    assert decisions[0].source == "llm"
    assert decisions[1].status is PiiStatus.PII
    assert decisions[1].category == "other"
    assert decisions[1].confidence == 1.0
    assert decisions[1].reason == "LLM classified the column as pii."
    assert decisions[2].status is PiiStatus.PII
    assert decisions[2].category == "identifier"
    assert decisions[2].reason == "Identifies a customer."


def test_llm_classify_batch_empty_input_makes_no_llm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("must not invoke LLM for empty batch")

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", unexpected)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    assert classifier.classify_batch([]) == []


def test_llm_classify_batch_mixed_tables_includes_per_column_table_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_payloads: list[dict[str, object]] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        seen_payloads.append(json.loads(str(messages[-1].content)))
        return schema.model_validate(
            {
                "results": [
                    {"index": 0, "status": "not_pii", "confidence": 0.9},
                    {"index": 1, "status": "not_pii", "confidence": 0.9},
                ]
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decisions = classifier.classify_batch(
        [
            ColumnInput(column_name="code", table_name="orders"),
            ColumnInput(column_name="code", table_name="customers"),
        ]
    )

    assert len(decisions) == 2
    assert seen_payloads == [
        {
            "columns": [
                {
                    "index": 0,
                    "column_name": "code",
                    "table_name": "orders",
                    "description": None,
                },
                {
                    "index": 1,
                    "column_name": "code",
                    "table_name": "customers",
                    "description": None,
                },
            ]
        }
    ]


def test_llm_classify_batch_falls_back_only_for_missing_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single_calls: list[str] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        if schema is detector_module._PiiBatchResponse:
            return schema.model_validate(
                {
                    "results": [
                        {"index": 0, "status": "not_pii", "confidence": 0.9},
                        {"index": 2, "status": "not_pii", "confidence": 0.8},
                    ]
                }
            )
        single_calls.append(str(payload["column_name"]))
        return schema.model_validate(
            {
                "status": "pii",
                "category": "notes",
                "confidence": 0.92,
                "reason": "Free-text person note.",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]
    columns = [
        ColumnInput(column_name="code", table_name="customers"),
        ColumnInput(column_name="note", table_name="customers"),
        ColumnInput(column_name="value", table_name="customers"),
    ]

    decisions = classifier.classify_batch(columns)

    assert single_calls == ["note"]
    assert [d.status for d in decisions] == [
        PiiStatus.NOT_PII,
        PiiStatus.PII,
        PiiStatus.NOT_PII,
    ]
    assert decisions[1].category == "notes"


def test_llm_classify_batch_falls_back_for_duplicate_and_out_of_range_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single_calls: list[str] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        if schema is detector_module._PiiBatchResponse:
            return schema.model_validate(
                {
                    "results": [
                        {"index": 0, "status": "pii", "confidence": 0.9},
                        {"index": 0, "status": "not_pii", "confidence": 0.9},
                        {"index": 1, "status": "not_pii", "confidence": 0.88},
                        {"index": 99, "status": "pii", "confidence": 1.0},
                    ]
                }
            )
        single_calls.append(str(payload["column_name"]))
        return schema.model_validate(
            {
                "status": "pii",
                "category": "identifier",
                "confidence": 0.95,
                "reason": "Single fallback.",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decisions = classifier.classify_batch(
        [
            ColumnInput(column_name="code", table_name="customers"),
            ColumnInput(column_name="status", table_name="customers"),
        ]
    )

    assert single_calls == ["code"]
    assert decisions[0].status is PiiStatus.PII
    assert decisions[0].reason == "Single fallback."
    assert decisions[1].status is PiiStatus.NOT_PII
    assert decisions[1].confidence == 0.88


@pytest.mark.parametrize("batch_failure", [RuntimeError("timeout"), None])
def test_llm_classify_batch_error_falls_back_to_single_then_review(
    monkeypatch: pytest.MonkeyPatch,
    batch_failure: Exception | None,
) -> None:
    single_calls: list[str] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        if schema is detector_module._PiiBatchResponse:
            if batch_failure is not None:
                raise batch_failure
            return None
        col_name = str(payload["column_name"])
        single_calls.append(col_name)
        if col_name == "note":
            raise RuntimeError("single failed")
        return schema.model_validate(
            {
                "status": "not_pii",
                "confidence": 0.8,
                "reason": "Single succeeded.",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decisions = classifier.classify_batch(
        [
            ColumnInput(column_name="code", table_name="customers"),
            ColumnInput(column_name="note", table_name="customers"),
        ]
    )

    assert single_calls == ["code", "note"]
    assert decisions[0].status is PiiStatus.NOT_PII
    assert decisions[0].source == "llm"
    assert decisions[1].status is PiiStatus.REVIEW
    assert decisions[1].source == "fallback"
    assert decisions[1].reason == "Classifier failed: RuntimeError."


def test_detect_many_groups_undecided_columns_by_table_and_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_calls: list[list[str]] = []
    single_calls: list[str] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        if schema is detector_module._PiiBatchResponse:
            cols = payload["columns"]
            batch_calls.append(
                [f"{payload['table_name']}.{col['column_name']}" for col in cols]
            )
            return schema.model_validate(
                {
                    "results": [
                        {
                            "index": col["index"],
                            "status": "not_pii",
                            "confidence": 0.82,
                            "reason": f"batch:{col['column_name']}",
                        }
                        for col in cols
                    ]
                }
            )
        single_calls.append(f"{payload['table_name']}.{payload['column_name']}")
        return schema.model_validate(
            {
                "status": "not_pii",
                "confidence": 0.81,
                "reason": f"single:{payload['column_name']}",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    detector = PiiDetector(
        LlmPiiClassifier(llm=object()),  # type: ignore[arg-type]
        max_workers=1,
        batch_size=2,
    )

    columns = [
        ColumnInput(column_name="email", table_name="customers"),
        ColumnInput(column_name="code", table_name="customers"),
        ColumnInput(column_name="ref_a", table_name="orders"),
        ColumnInput(column_name="note", table_name="customers"),
        ColumnInput(column_name="code", table_name="customers"),
        ColumnInput(column_name="product_name", table_name="products"),
        ColumnInput(column_name="ref_b", table_name="orders"),
        ColumnInput(column_name="extra", table_name="customers"),
        ColumnInput(column_name="flag", table_name="audit"),
    ]

    results = detector.detect_many(columns)

    assert [col for col, _ in results] == columns
    assert results[0][1].source == "rules"
    assert results[0][1].status is PiiStatus.PII
    assert results[5][1].source == "rules"
    assert results[5][1].status is PiiStatus.NOT_PII
    assert results[1][1] == results[4][1]
    assert batch_calls == [
        ["customers.code", "customers.note"],
        ["orders.ref_a", "orders.ref_b"],
    ]
    assert single_calls == ["customers.extra", "audit.flag"]


def test_detect_many_executes_table_batches_concurrently() -> None:
    barrier = Barrier(2)

    class ConcurrentBatchBackend:
        def classify(self, column: ColumnInput) -> PiiDecision:
            raise AssertionError("single classify should not be called")

        def classify_batch(self, columns: Sequence[ColumnInput]) -> list[PiiDecision]:
            barrier.wait(timeout=2)
            return [
                PiiDecision(
                    status=PiiStatus.NOT_PII,
                    category=None,
                    confidence=0.9,
                    reason=column.column_name,
                    source="batch_stub",
                )
                for column in columns
            ]

    columns = [
        ColumnInput(column_name="code", table_name="orders"),
        ColumnInput(column_name="note", table_name="orders"),
        ColumnInput(column_name="code", table_name="events"),
        ColumnInput(column_name="note", table_name="events"),
    ]
    results = PiiDetector(ConcurrentBatchBackend(), max_workers=2).detect_many(columns)

    assert [col for col, _ in results] == columns
    assert all(dec.source == "batch_stub" for _, dec in results)


def test_detect_many_falls_back_on_custom_batch_backend_errors() -> None:
    class BrokenBatchBackend:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.single_calls: list[str] = []

        def classify(self, column: ColumnInput) -> PiiDecision:
            self.single_calls.append(column.column_name)
            if column.column_name == "note":
                raise RuntimeError("single also failed")
            return PiiDecision(
                status=PiiStatus.NOT_PII,
                category=None,
                confidence=0.8,
                reason="single fallback",
                source="stub",
            )

        def classify_batch(self, columns: Sequence[ColumnInput]) -> list[PiiDecision]:
            if self.mode == "raise":
                raise RuntimeError("batch boom")
            if self.mode == "invalid_element":
                return [None, None]  # type: ignore[list-item]
            return [
                PiiDecision(
                    status=PiiStatus.NOT_PII,
                    category=None,
                    confidence=0.8,
                    reason="short",
                    source="stub",
                )
            ]

    columns = [
        ColumnInput(column_name="code", table_name="events"),
        ColumnInput(column_name="note", table_name="events"),
    ]
    for mode in ("raise", "short", "invalid_element"):
        backend = BrokenBatchBackend(mode)
        results = PiiDetector(backend, max_workers=1).detect_many(columns)
        assert backend.single_calls == ["code", "note"]
        assert results[0][1].status is PiiStatus.NOT_PII
        assert results[0][1].source == "stub"
        assert results[1][1].status is PiiStatus.REVIEW
        assert results[1][1].source == "fallback"


def test_detector_validates_and_reads_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        PiiDetector(batch_size=0)

    monkeypatch.setattr(detector_module, "PII_LLM_BATCH_SIZE", 2)
    seen_batches: list[int] = []

    class CountingBatchBackend:
        def classify(self, column: ColumnInput) -> PiiDecision:
            seen_batches.append(1)
            return PiiDecision(PiiStatus.NOT_PII, None, 0.9, "ok", "stub")

        def classify_batch(self, columns: Sequence[ColumnInput]) -> list[PiiDecision]:
            seen_batches.append(len(columns))
            return [
                PiiDecision(PiiStatus.NOT_PII, None, 0.9, "ok", "stub") for _ in columns
            ]

    columns = [
        ColumnInput(column_name=f"col_{idx}", table_name="events") for idx in range(5)
    ]
    PiiDetector(CountingBatchBackend(), max_workers=1).detect_many(columns)
    assert seen_batches == [2, 2, 1]


def test_detect_many_all_rule_decided_never_calls_backend() -> None:
    class FailingEverythingBackend:
        def classify(self, _column: ColumnInput) -> PiiDecision:
            raise AssertionError("classify must not be called")

        def classify_batch(self, _columns: Sequence[ColumnInput]) -> list[PiiDecision]:
            raise AssertionError("classify_batch must not be called")

    columns = [
        ColumnInput(column_name="email_address", table_name="customers"),
        ColumnInput(column_name="product_name", table_name="products"),
    ]
    results = PiiDetector(FailingEverythingBackend()).detect_many(columns)

    assert [dec.source for _, dec in results] == ["rules", "rules"]


@pytest.mark.parametrize(
    "bad_index",
    [True, False, -1, "0", "1", 0.0, 1.0, 1.5, None],
)
def test_pii_batch_item_rejects_non_integer_and_negative_indices(
    bad_index: object,
) -> None:
    payload = {"index": bad_index, "status": "pii", "confidence": 0.9}
    with pytest.raises(ValidationError):
        detector_module._PiiBatchItem.model_validate(payload)
    with pytest.raises(ValidationError):
        detector_module._PiiBatchItem.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize("via_json", [False, True])
def test_llm_classify_batch_rejects_non_integer_indices_and_preserves_siblings(
    monkeypatch: pytest.MonkeyPatch,
    via_json: bool,
) -> None:
    single_calls: list[str] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        if schema is detector_module._PiiBatchResponse:
            raw = {
                "results": [
                    {
                        "index": 0,
                        "status": "pii",
                        "category": "identifier",
                        "confidence": 0.95,
                        "reason": "Valid batch decision.",
                    },
                    {"index": True, "status": "not_pii", "confidence": 0.9},
                    {"index": False, "status": "not_pii", "confidence": 0.9},
                    {"index": "2", "status": "not_pii", "confidence": 0.9},
                    {"index": 2.0, "status": "not_pii", "confidence": 0.9},
                ]
            }
            if via_json:
                return schema.model_validate_json(json.dumps(raw))
            return schema.model_validate(raw)
        col_name = str(payload["column_name"])
        single_calls.append(col_name)
        if col_name == "code":
            raise RuntimeError("valid sibling must not be retried")
        return schema.model_validate(
            {
                "status": "pii",
                "category": "notes",
                "confidence": 0.91,
                "reason": f"single:{col_name}",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decisions = classifier.classify_batch(
        [
            ColumnInput(column_name="code", table_name="customers"),
            ColumnInput(column_name="note", table_name="customers"),
            ColumnInput(column_name="flag", table_name="customers"),
        ]
    )

    assert single_calls == ["note", "flag"]
    assert decisions[0].status is PiiStatus.PII
    assert decisions[0].category == "identifier"
    assert decisions[0].reason == "Valid batch decision."
    assert decisions[1].status is PiiStatus.PII
    assert decisions[1].reason == "single:note"
    assert decisions[2].status is PiiStatus.PII
    assert decisions[2].reason == "single:flag"


@pytest.mark.parametrize("via_json", [False, True])
def test_llm_classify_batch_validates_entries_independently_preserving_siblings(
    monkeypatch: pytest.MonkeyPatch,
    via_json: bool,
) -> None:
    single_calls: list[str] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        if schema is detector_module._PiiBatchResponse:
            raw = {
                "results": [
                    {
                        "index": 0,
                        "status": "pii",
                        "category": "identifier",
                        "confidence": 0.96,
                        "reason": "Batch PII decision.",
                    },
                    {"index": -1, "status": "not_pii", "confidence": 0.9},
                    {"index": 2, "status": "invalid_status", "confidence": 0.9},
                    {"index": 1, "status": "not_pii", "confidence": 1.5},
                    {"index": 1, "status": "not_pii", "extra_field": True},
                    None,
                ]
            }
            if via_json:
                return schema.model_validate_json(json.dumps(raw))
            return schema.model_validate(raw)
        col_name = str(payload["column_name"])
        single_calls.append(col_name)
        if col_name == "code":
            raise RuntimeError("index 0 single call fails if mistakenly retried")
        if col_name == "extra":
            raise RuntimeError("single failed for extra")
        return schema.model_validate(
            {
                "status": "not_pii",
                "confidence": 0.84,
                "reason": "Single fallback.",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decisions = classifier.classify_batch(
        [
            ColumnInput(column_name="code", table_name="customers"),
            ColumnInput(column_name="note", table_name="customers"),
            ColumnInput(column_name="extra", table_name="customers"),
        ]
    )

    assert single_calls == ["note", "extra"]
    assert decisions[0].status is PiiStatus.PII
    assert decisions[0].category == "identifier"
    assert decisions[0].confidence == 0.96
    assert decisions[0].reason == "Batch PII decision."
    assert decisions[1].status is PiiStatus.NOT_PII
    assert decisions[1].reason == "Single fallback."
    assert decisions[2].status is PiiStatus.REVIEW
    assert decisions[2].source == "fallback"


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"results": [{"index": -1, "status": "pii", "confidence": 0.9}]},
        {"results": [{"index": True, "status": "pii", "confidence": 0.9}]},
        {"results": [None, "malformed"]},
        {"results": "not_a_list"},
        {"results": None},
        {},
        {"results": [], "extra": 1},
    ],
)
def test_pii_batch_response_all_invalid_or_bad_shape_raises_validation_error(
    bad_payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        detector_module._PiiBatchResponse.model_validate(bad_payload)
    with pytest.raises(ValidationError):
        detector_module._PiiBatchResponse.model_validate_json(json.dumps(bad_payload))


def test_llm_classify_batch_empty_and_all_invalid_results_fall_back_per_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for raw in (
        {"results": []},
        {"results": [{"index": -1, "status": "not_pii", "confidence": 0.9}]},
        {"results": [{"index": True, "status": "not_pii", "confidence": 0.9}]},
    ):
        single_calls: list[str] = []

        def invoke(
            _llm: object,
            messages: list,
            schema: type,
            batch_payload: dict[str, object] = raw,
        ) -> object:
            payload = json.loads(str(messages[-1].content))
            if schema is detector_module._PiiBatchResponse:
                return schema.model_validate(batch_payload)
            col_name = str(payload["column_name"])
            single_calls.append(col_name)
            return schema.model_validate(
                {"status": "not_pii", "confidence": 0.8, "reason": f"single:{col_name}"}
            )

        monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
        classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]
        decisions = classifier.classify_batch(
            [
                ColumnInput(column_name="code", table_name="customers"),
                ColumnInput(column_name="note", table_name="customers"),
            ]
        )

        assert single_calls == ["code", "note"]
        assert [d.reason for d in decisions] == ["single:code", "single:note"]


def test_pii_batch_response_preserves_item_json_schema() -> None:
    schema = detector_module._PiiBatchResponse.model_json_schema()
    assert schema["properties"]["results"]["items"] == {"$ref": "#/$defs/_PiiBatchItem"}
    item_schema = schema["$defs"]["_PiiBatchItem"]
    assert item_schema["additionalProperties"] is False
    assert item_schema["properties"]["index"]["type"] == "integer"
    assert item_schema["properties"]["index"]["minimum"] == 0


def test_detect_many_retains_valid_batch_decisions_and_retries_only_invalid_positions() -> (
    None
):
    valid_pii = PiiDecision(
        status=PiiStatus.PII,
        category="identifier",
        confidence=0.95,
        reason="batch pii",
        source="custom_batch",
    )
    valid_not_pii = PiiDecision(
        status=PiiStatus.NOT_PII,
        category=None,
        confidence=0.9,
        reason="batch not pii",
        source="custom_batch",
    )

    class PartiallyInvalidBatchBackend:
        def __init__(self, batch_return: Sequence[object]) -> None:
            self._batch_return = batch_return
            self.single_calls: list[str] = []

        def classify(self, column: ColumnInput) -> PiiDecision:
            self.single_calls.append(column.column_name)
            if column.column_name in {"code", "extra"}:
                raise RuntimeError("valid position must not be retried")
            return PiiDecision(
                status=PiiStatus.NOT_PII,
                category=None,
                confidence=0.85,
                reason="single fallback",
                source="custom_single",
            )

        def classify_batch(self, _columns: Sequence[ColumnInput]) -> list[PiiDecision]:
            return self._batch_return  # type: ignore[return-value]

    columns = [
        ColumnInput(column_name="code", table_name="events"),
        ColumnInput(column_name="note", table_name="events"),
        ColumnInput(column_name="extra", table_name="events"),
    ]

    for batch_return in (
        [valid_pii, None, valid_not_pii],
        (valid_pii, "not_a_decision", valid_not_pii),
    ):
        backend = PartiallyInvalidBatchBackend(batch_return)
        results = PiiDetector(backend, max_workers=1).detect_many(columns)
        assert backend.single_calls == ["note"]
        assert results[0][1] == valid_pii
        assert results[1][1].status is PiiStatus.NOT_PII
        assert results[1][1].source == "custom_single"
        assert results[2][1] == valid_not_pii


def test_detect_many_retains_valid_decision_even_when_all_single_fallbacks_fail() -> (
    None
):
    valid_pii = PiiDecision(
        status=PiiStatus.PII,
        category="identifier",
        confidence=0.95,
        reason="batch pii",
        source="custom_batch",
    )

    class AlwaysFailingSingleBatchBackend:
        def __init__(self) -> None:
            self.single_calls: list[str] = []

        def classify(self, column: ColumnInput) -> PiiDecision:
            self.single_calls.append(column.column_name)
            raise RuntimeError("single unavailable")

        def classify_batch(self, _columns: Sequence[ColumnInput]) -> list[PiiDecision]:
            return [valid_pii, None]  # type: ignore[list-item]

    columns = [
        ColumnInput(column_name="code", table_name="events"),
        ColumnInput(column_name="note", table_name="events"),
    ]
    backend = AlwaysFailingSingleBatchBackend()
    results = PiiDetector(backend, max_workers=1).detect_many(columns)

    assert backend.single_calls == ["note"]
    assert results[0][1] == valid_pii
    assert results[1][1].status is PiiStatus.REVIEW
    assert results[1][1].source == "fallback"


def test_llm_classify_batch_boolean_true_does_not_collide_with_valid_index_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single_calls: list[str] = []

    def invoke(_llm: object, messages: list, schema: type) -> object:
        payload = json.loads(str(messages[-1].content))
        if schema is detector_module._PiiBatchResponse:
            return schema.model_validate(
                {
                    "results": [
                        {"index": 0, "status": "pii", "confidence": 0.9},
                        {"index": 0, "status": "not_pii", "confidence": 0.9},
                        {
                            "index": 1,
                            "status": "pii",
                            "category": "email_address",
                            "confidence": 0.95,
                            "reason": "Valid index 1.",
                        },
                        {"index": True, "status": "not_pii", "confidence": 0.9},
                        {"index": -1, "status": "not_pii", "confidence": 0.9},
                        {"index": 99, "status": "not_pii", "confidence": 0.9},
                        {"index": 2, "status": "not_pii", "confidence": 2.0},
                        {
                            "index": 3,
                            "status": "not_pii",
                            "confidence": 0.85,
                            "reason": "Valid index 3.",
                        },
                    ]
                }
            )
        col_name = str(payload["column_name"])
        single_calls.append(col_name)
        return schema.model_validate(
            {
                "status": "not_pii",
                "confidence": 0.8,
                "reason": f"single:{col_name}",
            }
        )

    monkeypatch.setattr(detector_module, "invoke_with_structured_output", invoke)
    classifier = LlmPiiClassifier(llm=object())  # type: ignore[arg-type]

    decisions = classifier.classify_batch(
        [
            ColumnInput(column_name="c0", table_name="customers"),
            ColumnInput(column_name="c1", table_name="customers"),
            ColumnInput(column_name="c2", table_name="customers"),
            ColumnInput(column_name="c3", table_name="customers"),
        ]
    )

    assert single_calls == ["c0", "c2"]
    assert decisions[0].reason == "single:c0"
    assert decisions[1].status is PiiStatus.PII
    assert decisions[1].reason == "Valid index 1."
    assert decisions[2].reason == "single:c2"
    assert decisions[3].status is PiiStatus.NOT_PII
    assert decisions[3].reason == "Valid index 3."


def test_llm_classify_batch_through_invoke_with_structured_output_retries_all_invalid() -> (
    None
):
    """Real invoke_with_structured_output preserves mixed batches on attempt 1
    and still retries/falls back on all-invalid batch payloads."""

    class StubStructuredLlm:
        def __init__(self, batch_raw: dict[str, object]) -> None:
            self.batch_raw = batch_raw
            self.batch_attempts = 0
            self.single_calls: list[str] = []

        def with_structured_output(self, schema: type, **_kwargs: object) -> object:
            parent = self

            class _Runnable:
                def invoke(self, messages: list) -> object:
                    if schema is detector_module._PiiBatchResponse:
                        parent.batch_attempts += 1
                        return schema.model_validate(parent.batch_raw)
                    payload = json.loads(str(messages[-1].content))
                    col_name = str(payload["column_name"])
                    parent.single_calls.append(col_name)
                    return schema.model_validate(
                        {
                            "status": "not_pii",
                            "confidence": 0.8,
                            "reason": f"single:{col_name}",
                        }
                    )

            return _Runnable()

    columns = [
        ColumnInput(column_name="code", table_name="customers"),
        ColumnInput(column_name="note", table_name="customers"),
    ]

    mixed_llm = StubStructuredLlm(
        {
            "results": [
                {
                    "index": 0,
                    "status": "pii",
                    "category": "identifier",
                    "confidence": 0.94,
                    "reason": "batch:code",
                },
                {"index": -1, "status": "not_pii", "confidence": 0.9},
            ]
        }
    )
    mixed_decisions = LlmPiiClassifier(llm=mixed_llm).classify_batch(columns)  # type: ignore[arg-type]
    assert mixed_llm.batch_attempts == 1
    assert mixed_llm.single_calls == ["note"]
    assert mixed_decisions[0].reason == "batch:code"
    assert mixed_decisions[1].reason == "single:note"

    all_invalid_llm = StubStructuredLlm(
        {"results": [{"index": -1, "status": "not_pii", "confidence": 0.9}]}
    )
    fallback_decisions = LlmPiiClassifier(llm=all_invalid_llm).classify_batch(columns)  # type: ignore[arg-type]
    assert all_invalid_llm.batch_attempts == 3
    assert all_invalid_llm.single_calls == ["code", "note"]
    assert [d.reason for d in fallback_decisions] == ["single:code", "single:note"]


@pytest.mark.parametrize(
    "bad_return",
    [
        [PiiDecision(PiiStatus.NOT_PII, None, 0.9, "short", "stub")],
        [
            PiiDecision(PiiStatus.NOT_PII, None, 0.9, "extra", "stub"),
            PiiDecision(PiiStatus.NOT_PII, None, 0.9, "extra", "stub"),
            PiiDecision(PiiStatus.NOT_PII, None, 0.9, "extra", "stub"),
        ],
        "ab",
        b"ab",
        bytearray(b"ab"),
        memoryview(b"ab"),
        {
            PiiDecision(PiiStatus.NOT_PII, None, 0.9, "set1", "stub"),
            PiiDecision(PiiStatus.PII, "other", 0.9, "set2", "stub"),
        },
        {
            "code": PiiDecision(PiiStatus.NOT_PII, None, 0.9, "dict", "stub"),
            "note": None,
        },
        None,
    ],
)
def test_detect_many_falls_back_whole_batch_for_unusable_sequence_shapes(
    bad_return: object,
) -> None:
    class UnusableShapeBatchBackend:
        def __init__(self) -> None:
            self.single_calls: list[str] = []

        def classify(self, column: ColumnInput) -> PiiDecision:
            self.single_calls.append(column.column_name)
            return PiiDecision(
                status=PiiStatus.NOT_PII,
                category=None,
                confidence=0.8,
                reason=f"single:{column.column_name}",
                source="stub",
            )

        def classify_batch(self, _columns: Sequence[ColumnInput]) -> list[PiiDecision]:
            return bad_return  # type: ignore[return-value]

    columns = [
        ColumnInput(column_name="code", table_name="events"),
        ColumnInput(column_name="note", table_name="events"),
    ]
    backend = UnusableShapeBatchBackend()
    results = PiiDetector(backend, max_workers=1).detect_many(columns)

    assert backend.single_calls == ["code", "note"]
    assert [dec.reason for _, dec in results] == ["single:code", "single:note"]
