# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KumoRFM through the ReAct agent: the ``predict`` tool and the modes that offer it."""

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from auto_ontology.infra import feature_flags
from auto_ontology.retrieval import kumo
from auto_ontology.retrieval.kumo import rag
from auto_ontology.retrieval.text_to_sql import main, pipeline
from auto_ontology.retrieval.text_to_sql.react import agent as agent_module
from auto_ontology.retrieval.text_to_sql.react import loop
from auto_ontology.retrieval.text_to_sql.react import predict as predict_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import EpisodeResult
from auto_ontology.retrieval.text_to_sql.react.mode import EpisodeMode, episode_mode
from auto_ontology.retrieval.text_to_sql.react.predict import Prediction, predict
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import ScriptedModel, call

PREDICTED = {
    "response": "Customer 7 is likely to churn.",
    "sql_code": "PREDICT COUNT(orders.*, 0, 30, days) = 0 FOR customers.id = 7",
    "sql_columns": ["ENTITY", "True_PROB"],
    "custom_analyses_used": [],
    "sql_response_from_db": [{"ENTITY": 7, "True_PROB": 0.8}],
}

CUSTOMERS = {"id": "t1", "name": "customers", "database_name": "shop"}


class _Built:
    """Stands in for a KumoRFM ``PredictionContext``."""


@pytest.fixture
def kumo_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {"build": None, "run": None, "result": _Built()}

    def build(connectors, tables, join_paths=None, examples=None):
        seen["build"] = {"tables": tables, "join_paths": join_paths}
        return seen["result"]

    def run(question, llm, context, *, organization="", **origins):
        seen["run"] = question
        seen["organization"] = organization
        seen["origins"] = origins
        return seen.get("result_response", PREDICTED)

    monkeypatch.setattr(kumo, "PredictionContext", _Built)
    monkeypatch.setattr(kumo, "build_prediction_context", build)
    monkeypatch.setattr(kumo, "run_prediction", run)
    monkeypatch.setattr(predict_module, "get_semantic_objects_retriever", lambda: None)
    monkeypatch.setattr(rag, "fetch_pql_examples", lambda _retriever, _q: [])
    return seen


def _ctx(**kwargs: Any) -> ToolContext:
    return ToolContext(
        connectors=[SimpleNamespace(database_name="shop", dialect="sqlite")],
        question=kwargs.pop("question", "Which customers will churn next month?"),
        **kwargs,
    )


def _set_flag(monkeypatch: pytest.MonkeyPatch, *, flag: bool) -> list[str]:
    """Pin ``kumo_prediction_enabled``; return the flag keys that were read."""
    read: list[str] = []

    def is_flag_enabled(key: str) -> bool:
        read.append(key)
        return flag

    monkeypatch.setattr(feature_flags, "is_flag_enabled", is_flag_enabled)
    return read


@pytest.mark.parametrize(
    ("override", "flag", "mode"),
    [
        (True, True, EpisodeMode.PREDICT),
        (True, False, EpisodeMode.PREDICT),
        (False, True, EpisodeMode.SQL),
        (False, False, EpisodeMode.SQL),
        (None, True, EpisodeMode.AUTO),
        (None, False, EpisodeMode.SQL),
    ],
)
def test_the_request_picks_the_mode(
    monkeypatch: pytest.MonkeyPatch,
    override: bool | None,
    flag: bool,
    mode: EpisodeMode,
) -> None:
    _set_flag(monkeypatch, flag=flag)

    assert episode_mode(override) is mode


@pytest.mark.parametrize("url", ["", "http://nim"])
def test_the_flag_alone_decides_whatever_the_url_is(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """``KUMO_RFM_API_URL`` is not consulted: set or unset, the flag decides."""
    monkeypatch.setenv("KUMO_RFM_API_URL", url)
    _set_flag(monkeypatch, flag=True)
    assert episode_mode(None) is EpisodeMode.AUTO
    _set_flag(monkeypatch, flag=False)
    assert episode_mode(None) is EpisodeMode.SQL


def test_prediction_is_off_until_the_flag_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KUMO_RFM_API_URL", "http://nim")
    monkeypatch.delenv("KUMO_PREDICTION_ENABLED", raising=False)
    monkeypatch.setattr(feature_flags, "_read_stored_flag", lambda _key: None)

    assert feature_flags.get_flag("kumo_prediction_enabled").default is False
    assert episode_mode(None) is EpisodeMode.SQL


@pytest.mark.parametrize("source", ["postgres", "env"])
def test_a_set_flag_turns_prediction_on(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    stored = True if source == "postgres" else None
    monkeypatch.setattr(feature_flags, "_read_stored_flag", lambda _key: stored)
    if source == "env":
        monkeypatch.setenv("KUMO_PREDICTION_ENABLED", "true")

    assert episode_mode(None) is EpisodeMode.AUTO


def test_forcing_a_prediction_with_the_flag_off_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_flag(monkeypatch, flag=False)

    with pytest.raises(ValueError, match="not enabled on this deployment"):
        main._build_state(
            {
                "question": "q",
                "connectors": [object()],
                "data_retriever": object(),
                "prediction": True,
            }
        )


def test_predict_builds_over_the_tables_in_view(kumo_calls: dict[str, Any]) -> None:
    ctx = _ctx(seen_tables={"t1": CUSTOMERS})
    ctx.join_paths.append({"path": [{"source_table": "orders"}]})

    observation, prediction = predict(ctx)

    assert observation == "Prediction complete."
    assert prediction == Prediction(PREDICTED, database="shop")
    assert kumo_calls["build"]["tables"] == [CUSTOMERS]
    assert kumo_calls["build"]["join_paths"] == ctx.join_paths
    assert kumo_calls["run"] == "Which customers will churn next month?"
    assert kumo_calls["origins"] == {}


def test_predict_hands_kumo_the_organization_context(
    kumo_calls: dict[str, Any],
) -> None:
    glossary = "GLOSSARY\n- MRR: monthly recurring revenue"
    ctx = _ctx(seen_tables={"t1": CUSTOMERS}, custom_prompts=glossary)

    predict(ctx)

    assert kumo_calls["organization"] == glossary


def test_a_refused_build_is_an_observation(kumo_calls: dict[str, Any]) -> None:
    kumo_calls["result"] = {"response": "No relevant tables were available."}
    ctx = _ctx(seen_tables={"t1": CUSTOMERS})

    observation, prediction = predict(ctx)

    assert prediction is None
    assert "No relevant tables were available." in observation
    assert ctx.prediction_refusal == "No relevant tables were available."


def test_predict_needs_tables_first(kumo_calls: dict[str, Any]) -> None:
    observation, prediction = predict(_ctx())

    assert prediction is None
    assert observation.startswith("Error: no tables")
    assert kumo_calls["build"] is None


def test_predict_calls_are_bounded(
    kumo_calls: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_PREDICT_CALLS", "1")
    kumo_calls["result"] = {"response": "refused"}
    ctx = _ctx(seen_tables={"t1": CUSTOMERS})

    predict(ctx)
    observation, _ = predict(ctx)

    assert observation == "No predict calls left in this episode."


def _reply(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def test_a_prediction_ends_the_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop, "retrieve", lambda _ctx, query, kinds=None: "TABLE x")
    monkeypatch.setattr(
        loop, "predict", lambda _ctx: ("Prediction complete.", Prediction(PREDICTED))
    )
    model = ScriptedModel(
        [_reply(call("retrieve", "1", query="customers")), _reply(call("predict", "2"))]
    )

    result = loop.run_episode(model, _ctx(), "q", mode=EpisodeMode.PREDICT)

    assert result.reason == "predicted"
    assert result.prediction == Prediction(PREDICTED)
    assert result.submission is None
    assert model.bound_tool_names[0] == ["retrieve", "predict"]


def test_sql_mode_does_not_offer_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedModel([_reply(call("predict", "1"))])

    result = loop.run_episode(model, _ctx(), "q", mode=EpisodeMode.SQL)

    assert "predict" not in model.bound_tool_names[0]
    observation = [t for t in result.trajectory if t["role"] == "tool"][0]["content"]
    assert observation.startswith("Unknown tool 'predict'")


def test_auto_mode_offers_both_answers() -> None:
    model = ScriptedModel([])

    loop.run_episode(model, _ctx(), "q", mode=EpisodeMode.AUTO)

    assert model.bound_tool_names[0] == ["retrieve", "run_sql", "submit", "predict"]


def _state(**extra: Any) -> dict:
    return {
        "initial_question": "Which customers will churn next month?",
        "evidence": "",
        "llm": SimpleNamespace(),
        "messages": [],
        "connectors": [SimpleNamespace(database_name="shop", dialect="sqlite")],
        "semantic_retriever": object(),
        "path_state": {"target_db": "shop"},
        **extra,
    }


def test_the_prediction_is_the_final_response(monkeypatch: pytest.MonkeyPatch) -> None:
    episode = EpisodeResult(None, "predicted", 2, [], prediction=Prediction(PREDICTED))
    monkeypatch.setattr(agent_module, "run_episode", lambda *a, **k: episode)

    result = agent_module.ReactSQLAgent().execute(_state(prediction_override=True))

    assert result["decision"] == "predicted"
    assert result["path_state"]["final_response"] == PREDICTED
    assert result["path_state"]["target_db"] == "shop"
    assert result["messages"][-1].content == PREDICTED["response"]
    assert pipeline.route_react(result) is None


def test_a_failed_prediction_is_not_an_answer(kumo_calls: dict[str, Any]) -> None:
    failed = {**PREDICTED, "response": "Prediction could not be completed."}
    kumo_calls["result_response"] = {**failed, "answered": False}

    _observation, prediction = predict(_ctx(seen_tables={"t1": CUSTOMERS}))

    assert prediction == Prediction(failed, answered=False, database="shop")


def test_a_prediction_names_the_database_it_was_built_over(
    kumo_calls: dict[str, Any],
) -> None:
    """With two databases and none requested, the tables in view pick one."""

    ctx = ToolContext(
        connectors=[
            SimpleNamespace(database_name="shop", dialect="sqlite"),
            SimpleNamespace(database_name="warehouse", dialect="sqlite"),
        ],
        question="Which customers will churn next month?",
        seen_tables={"t1": CUSTOMERS},
    )

    _observation, prediction = predict(ctx)

    assert prediction is not None
    assert prediction.database == "shop"


def test_a_prediction_that_raised_is_not_an_answer(
    kumo_calls: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("kumo down")

    monkeypatch.setattr(kumo, "run_prediction", boom)

    _observation, prediction = predict(_ctx(seen_tables={"t1": CUSTOMERS}))

    assert prediction is not None
    assert prediction.answered is False
    assert "answered" not in prediction.response


def test_an_unanswered_prediction_records_no_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored database marks a turn as answered; a prediction that only
    explains why it failed is not one."""

    prediction = Prediction(PREDICTED, answered=False)
    episode = EpisodeResult(None, "predicted", 2, [], prediction=prediction)
    monkeypatch.setattr(agent_module, "run_episode", lambda *a, **k: episode)

    result = agent_module.ReactSQLAgent().execute(_state(prediction_override=True))

    assert result["decision"] == "predicted"
    assert result["path_state"]["target_db"] is None


def test_a_routed_prediction_records_its_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction = Prediction(PREDICTED, database="warehouse")
    episode = EpisodeResult(None, "predicted", 2, [], prediction=prediction)
    monkeypatch.setattr(agent_module, "run_episode", lambda *a, **k: episode)
    state = _state(prediction_override=True)
    state["path_state"] = {}

    result = agent_module.ReactSQLAgent().execute(state)

    assert result["path_state"]["target_db"] == "warehouse"


def test_a_refusal_explains_an_unanswered_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def episode(_llm, ctx, **_kwargs):
        ctx.prediction_refusal = "This question covers too many customers."
        return EpisodeResult(None, "budget_exhausted", 2, [])

    monkeypatch.setattr(agent_module, "run_episode", episode)

    result = agent_module.ReactSQLAgent().execute(_state(prediction_override=True))

    assert result["decision"] == "unconstructable"
    assert result["path_state"]["unconstructable_explanation"] == (
        "This question covers too many customers."
    )


def test_a_prediction_ends_the_pipeline_without_formatting() -> None:
    calls: list[str] = []

    def step(name: str, output: dict) -> Any:
        def run(_state: Any) -> dict:
            calls.append(name)
            return output

        return run

    steps = {
        "react_sql_agent": step("react_sql_agent", {"decision": "predicted"}),
        "format_and_respond": step("format_and_respond", {}),
        "unconstructable_sql_response": step("unconstructable_sql_response", {}),
    }

    list(pipeline.run_steps({"path_state": {}, "decision": ""}, steps))

    assert calls == ["react_sql_agent"]


def test_provenance_reaches_the_final_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.agents.response import ResponseAgent
    from auto_ontology.retrieval.text_to_sql.react.loop import Submission

    saved = "SELECT SUM(order_line__quantity) FROM order_lines WHERE order_line__quantity >= 20"
    submitted = "SELECT SUM(quantity) FROM order_lines WHERE quantity >= 20"

    def episode(_llm: Any, ctx: ToolContext, **_kwargs: Any) -> EpisodeResult:
        ctx.shown_analyses["a1"] = {"id": "a1", "name": "bulk_units", "sql": saved}
        db = SimpleNamespace(result=[{"sum": 3}])
        return EpisodeResult(Submission(submitted, "Done.", "", db), "submitted", 1, [])

    monkeypatch.setattr(agent_module, "run_episode", episode)

    state = _state()
    out = agent_module.ReactSQLAgent().execute(state)
    assert out["decision"] == "valid_sql"
    final = ResponseAgent().execute(
        {**state, "messages": [], "path_state": out["path_state"]}
    )["path_state"]["final_response"]

    used = final["custom_analyses_used"]
    assert [(e["id"], e["stage"]) for e in used] == [("a1", "reference")]
    assert used[0]["fingerprint"]


def test_a_prediction_and_an_unanswered_episode_report_retrieved_analyses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.agents.sql_unconstructable import (
        SQLUnconstructableAgent,
    )

    def episode(_llm: Any, ctx: ToolContext, **_kwargs: Any) -> EpisodeResult:
        ctx.shown_analyses["a1"] = {"id": "a1", "name": "n", "sql": "SELECT 1"}
        if ctx.question.startswith("predict"):
            return EpisodeResult(
                None, "predicted", 1, [], prediction=Prediction(PREDICTED)
            )
        return EpisodeResult(None, "budget_exhausted", 1, [])

    monkeypatch.setattr(agent_module, "run_episode", episode)

    predicted = agent_module.ReactSQLAgent().execute(
        _state(prediction_override=True, initial_question="predict churn")
    )
    stages = [
        e["stage"]
        for e in predicted["path_state"]["final_response"]["custom_analyses_used"]
    ]
    assert stages == ["retrieved"]

    unanswered = agent_module.ReactSQLAgent().execute(_state())
    final = SQLUnconstructableAgent().execute(
        {"messages": [], "path_state": unanswered["path_state"]}
    )["path_state"]["final_response"]
    assert [e["stage"] for e in final["custom_analyses_used"]] == ["retrieved"]


@pytest.mark.parametrize(
    "question",
    [
        "Forecast from sales data for Q2 2025.",
        "Forecast for customers who were active as of 2024-03-31.",
        "Forecast for customers active as of 2024-03-31.",
        "Forecast for customers who signed up between 2024-01-01 and 2024-06-01.",
    ],
)
def test_a_filter_or_source_is_not_a_forecast_origin(
    kumo_calls: dict[str, Any], question: str
) -> None:
    predict(_ctx(question=question, seen_tables={"t1": CUSTOMERS}))

    assert kumo_calls["origins"] == {}


@pytest.mark.parametrize(
    ("question", "filter_date"),
    [
        (
            "Which customers will churn next month for accounts created on 2024-01-01?",
            "2024-01-01",
        ),
        (
            "Forecast for customers who were active as of 2024-03-31.",
            "2024-03-31",
        ),
        (
            "Forecast for customers active as of 2024-03-31.",
            "2024-03-31",
        ),
        (
            "Forecast customers who signed up between 2024-01-01 and 2024-06-01.",
            "2024-01-01",
        ),
    ],
)
def test_the_planner_cannot_promote_a_filter_date_to_forecast_origin(
    kumo_calls: dict[str, Any], question: str, filter_date: str
) -> None:
    ctx = _ctx(question=question, seen_tables={"t1": CUSTOMERS})

    observation, prediction = predict(ctx, forecast_origin=filter_date)

    assert prediction is None
    assert "explicitly identified as an origin" in observation
    assert "forecast origin YYYY-MM-DD" in observation
    assert kumo_calls["build"] is None
    assert kumo_calls["run"] is None


def test_an_earlier_sentence_filter_does_not_hide_the_forecast_origin(
    kumo_calls: dict[str, Any],
) -> None:
    ctx = _ctx(
        question=(
            "Which customers who joined in 2023 will churn? Forecast as of 2024-03-31."
        ),
        seen_tables={"t1": CUSTOMERS},
    )

    _, prediction = predict(ctx)

    assert prediction == Prediction(PREDICTED, database="shop")
    assert kumo_calls["origins"] == {"anchor_time": pd.Timestamp("2024-03-31")}


def test_a_numeric_horizon_is_not_a_second_forecast_origin(
    kumo_calls: dict[str, Any],
) -> None:
    ctx = _ctx(
        question="Forecast churn as of 2024-03-31, 30 days ahead.",
        seen_tables={"t1": CUSTOMERS},
    )

    _, prediction = predict(ctx)

    assert prediction == Prediction(PREDICTED, database="shop")
    assert kumo_calls["origins"] == {"anchor_time": pd.Timestamp("2024-03-31")}


def test_a_dated_prediction_keeps_the_two_dates_separate(
    kumo_calls: dict[str, Any],
) -> None:
    ctx = _ctx(
        question="Forecast churn as of 2024-03-31 with a context cutoff of 2024-02-29.",
        seen_tables={"t1": CUSTOMERS},
    )

    _, prediction = predict(ctx)

    assert prediction == Prediction(PREDICTED, database="shop")
    assert kumo_calls["origins"] == {
        "anchor_time": pd.Timestamp("2024-03-31"),
        "context_anchor_time": pd.Timestamp("2024-02-29"),
    }


def test_the_episode_passes_through_the_planner_origin(kumo_calls) -> None:
    ctx = _ctx(
        question="Set 2024-03-31 as the starting point for the churn prediction.",
        seen_tables={"t1": CUSTOMERS},
    )
    model = ScriptedModel([_reply(call("predict", "1", forecast_origin="2024-03-31"))])

    result = loop.run_episode(model, ctx, ctx.question, mode=EpisodeMode.PREDICT)

    assert result.reason == "predicted"
    assert kumo_calls["origins"] == {"anchor_time": pd.Timestamp("2024-03-31")}


@pytest.mark.parametrize(
    ("question", "args", "message"),
    [
        ("Forecast churn as of 2025-02-29", {}, "invalid"),
        ("Forecast churn as of 2024-03-31T09:00:00Z", {}, "YYYY-MM-DD"),
        ("Forecast churn as of March 31, 2024", {}, "YYYY-MM-DD"),
        ("Forecast churn as of yesterday", {}, "YYYY-MM-DD"),
        ("Forecast churn as of 2024-03-31 or 2024-04-01", {}, "just one"),
        ("Forecast churn with context cutoff 2024-04-01", {}, "alongside"),
        ("Forecast as of 2024-03-31, context cutoff 2024-04-01", {}, "later"),
        ("Forecast churn", {"forecast_origin": "2024-04-01"}, "stated"),
        (
            "Forecast from the end of January",
            {"forecast_origin": "the end of January"},
            "YYYY-MM-DD",
        ),
    ],
)
def test_unsupported_origins_are_refused_before_graph_build(
    kumo_calls, question, args, message
) -> None:
    ctx = _ctx(question=question, seen_tables={"t1": CUSTOMERS})

    observation, prediction = predict(ctx, **args)

    assert prediction is None
    assert message in observation
    assert kumo_calls["build"] is None
    assert kumo_calls["run"] is None


def test_predict_refuses_when_target_or_seen_database_is_unavailable(
    kumo_calls: dict[str, Any],
) -> None:
    """Unavailable targets must never fall back to another loaded connector."""
    healthy = SimpleNamespace(database_name="sales", dialect="sqlite")
    hr_table = {"id": "t2", "name": "employees", "database_name": "hr"}

    # Explicit target database is unavailable.
    ctx_explicit = ToolContext(
        connectors=[healthy],
        question="Which employees will churn next month?",
        database_name="hr",
        database_chosen=True,
        unavailable_connectors=["hr"],
        seen_tables={"t2": hr_table},
    )
    obs, prediction = predict(ctx_explicit)
    assert prediction is None
    assert "currently unavailable" in obs
    assert kumo_calls["build"] is None

    # Unscoped episode whose shown tables live on an unavailable database.
    ctx_unscoped = ToolContext(
        connectors=[healthy],
        question="Which employees will churn next month?",
        database_name=None,
        database_chosen=False,
        unavailable_connectors=["hr"],
        seen_tables={"t2": hr_table},
    )
    obs, prediction = predict(ctx_unscoped)
    assert prediction is None
    assert "currently unavailable" in obs
    assert kumo_calls["build"] is None

    # Unnamed table during an outage must still be refused.
    ctx_unnamed = ToolContext(
        connectors=[healthy],
        question="Which customers will churn next month?",
        database_name=None,
        database_chosen=False,
        unavailable_connectors=["hr"],
        seen_tables={"t3": {"id": "t3", "name": "orders"}},
    )
    obs, prediction = predict(ctx_unnamed)
    assert prediction is None
    assert kumo_calls["build"] is None


def test_predict_allows_multi_db_prediction_when_unrelated_connector_is_unavailable(
    kumo_calls: dict[str, Any],
) -> None:
    """An unrelated pending database must not block a valid multi-DB prediction."""
    sales = SimpleNamespace(database_name="sales", dialect="sqlite")
    crm = SimpleNamespace(database_name="crm", dialect="sqlite")
    sales_table = {"id": "t1", "name": "orders", "database_name": "sales"}
    crm_table = {"id": "t2", "name": "accounts", "database_name": "crm"}

    ctx = ToolContext(
        connectors=[sales, crm],
        question="Which accounts will churn next month?",
        database_name=None,
        database_chosen=False,
        unavailable_connectors=["hr"],
        seen_tables={"t1": sales_table, "t2": crm_table},
    )

    obs, prediction = predict(ctx)
    assert obs == "Prediction complete."
    assert prediction == Prediction(PREDICTED, database=None)
    assert kumo_calls["build"]["tables"] == [sales_table, crm_table]

    # Touching the unavailable database alongside a healthy one is still refused.
    kumo_calls["build"] = None
    ctx_mixed = ToolContext(
        connectors=[sales, crm],
        question="Which employees will churn next month?",
        database_name=None,
        database_chosen=False,
        unavailable_connectors=["hr"],
        seen_tables={
            "t1": sales_table,
            "t3": {"id": "t3", "name": "employees", "database_name": "hr"},
        },
    )
    obs, prediction = predict(ctx_mixed)
    assert prediction is None
    assert "currently unavailable" in obs
    assert kumo_calls["build"] is None


def test_predict_enriches_pql_example_tables_with_database_name_during_outage(
    kumo_calls: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Example tables carry their database_name so loaded multi-DB predictions succeed."""
    sales = SimpleNamespace(database_name="sales", dialect="sqlite")
    crm = SimpleNamespace(database_name="crm", dialect="sqlite")
    sales_table = {"id": "t1", "name": "orders", "database_name": "sales"}
    crm_table = {"id": "t2", "name": "accounts", "database_name": "crm"}

    monkeypatch.setattr(
        rag,
        "fetch_pql_examples",
        lambda _retriever, _q: [
            {"query": "PREDICT COUNT(invoices.*, 0, 30, days) = 0 FOR accounts.id = 1"}
        ],
    )
    monkeypatch.setattr(
        predict_module,
        "fetch_table_by_name",
        lambda name: (
            {"id": "t_inv", "name": "invoices", "schema_name": "dbo", "pk": ["id"]}
            if name == "invoices"
            else None
        ),
    )
    monkeypatch.setattr(
        predict_module,
        "fetch_tables_by_ids",
        lambda ids: (
            [{"id": "t_inv", "database_name": "sales"}] if ids == ["t_inv"] else []
        ),
    )

    ctx = ToolContext(
        connectors=[sales, crm],
        question="Which accounts will churn next month?",
        database_name=None,
        database_chosen=False,
        unavailable_connectors=["hr"],
        seen_tables={"t1": sales_table, "t2": crm_table},
    )

    obs, prediction = predict(ctx)
    assert obs == "Prediction complete."
    assert prediction == Prediction(PREDICTED, database=None)
    example_table = next(
        t for t in kumo_calls["build"]["tables"] if t["name"] == "invoices"
    )
    assert example_table["database_name"] == "sales"
