# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A metric drafted for a question no metric answers (plan D43): offered in
the chat turn once the layer accepts it as an unsaved file, refused for an
``UNSUPPORTED`` shape, stored for its asker, and
confirmed: saved, compiled, served and answered in ``FOLLOW``, waiting for a
promotion in ``PINNED``, withdrawn when ``INVALID``, one at a time."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Any

import pytest
import yaml

from auto_ontology.dal import metrics as dal_metrics
from auto_ontology.dal import schema as s
from auto_ontology.dal.metric_drafts import get_draft
from auto_ontology.hopsworks.semantic_mirror import computed_metrics, mirror
from auto_ontology.hopsworks.semantic_project import Project
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeIssue,
    FakeSemanticLayerError,
    FakeSemanticProject,
    etag_of,
)
from auto_ontology.retrieval.semantic_chat import drafts
from auto_ontology.retrieval.semantic_chat.chat import REPAIRS, QueryRefused
from auto_ontology.retrieval.semantic_chat.drafts import (
    Confirmer,
    DraftBusy,
    DraftChanged,
    DraftNotFound,
)
from auto_ontology.retrieval.semantic_chat.tests.support import (
    TOKEN,
    FakeAsk,
    FakeClock,
    chat,
    draft,
    events,
    reply,
    result,
    wwi_catalog,
    wwi_system,
)
from auto_ontology.store import lease

ASKER = "meb10000"
NAME = "sales_products.stock_value"
PATH = f"models/drafted/{NAME}.yml"
ELEMENT = f"calculation:{NAME}"
QUESTION = "What is the value of the stock on hand?"
REVENUE = {
    "name": "total_revenue",
    "dataset": "sales_order_lines",
    "expr": "sum(quantity*unit_price)",
}


@pytest.fixture(autouse=True)
def no_drafts() -> Iterator[None]:
    """The drafts table is RonDB's, which no test's graph binding discards."""
    from auto_ontology.dal.session import store

    store().query_write(s.metric_drafts.delete())
    yield
    store().query_write(s.metric_drafts.delete())


def _no_wait() -> Any:
    return lease.held(drafts.LEASE, wait_seconds=0)


def _drafting(**fields: Any) -> Any:
    drafted = draft(**fields)
    return reply(
        "no_metric_fits",
        metrics=[drafts.name_of(drafted)],
        draft=drafted,
        explanation="No metric sums stock times price.",
    )


def _offered(
    fake: FakeSemanticProject, *replies: Any, question: str = QUESTION
) -> dict[str, Any]:
    ask = FakeAsk(list(replies))
    found = events(
        chat(fake, ask, draft_turn=_no_wait),
        question,
        asker=ASKER,
        conversation_id="c0nversation",
    )
    return result(found)


def _confirmer(fake: FakeSemanticProject, **options: Any) -> Confirmer:
    the_chat = chat(fake, FakeAsk([]))
    return Confirmer(
        open_project=lambda: Project(fake),
        answer=the_chat.run_record,
        refusal=(QueryRefused,),
        clock=options.pop("clock", FakeClock()),
        wait_seconds=0,
        **options,
    )


# ---------------------------------------------------------------------------
# In the chat turn
# ---------------------------------------------------------------------------


def test_a_draft_the_layer_accepts_is_offered_and_stored_pending_confirmation() -> None:
    fake, _ = wwi_system()

    answer = _offered(fake, _drafting())

    view = answer["draft"]
    assert (answer["state"], view["state"]) == ("pending_confirmation",) * 2
    assert view["words"] == (
        "Stock value (sales_products.stock_value): SUM(stock_on_hand * unit_price) "
        "over sales_products."
    )
    assert yaml.safe_load(view["definition"]) == {
        "knowledge": {
            "datasets": [
                {
                    "name": "sales_products",
                    "calculations": [
                        {
                            "name": "stock_value",
                            "label": "Stock value",
                            "description": (
                                "The value of the stock on hand at unit price."
                            ),
                            "expr": "SUM(stock_on_hand * unit_price)",
                        }
                    ],
                }
            ]
        }
    }
    assert (view["name"], view["label"]) == (NAME, "Stock value")
    assert view["hash"] == etag_of(view["definition"])
    [validated] = [c for c in fake.calls if c[0] == "validate"]
    assert validated[1] == [(PATH, view["definition"])]
    assert PATH not in fake.files, "an unconfirmed draft is never saved"
    stored = get_draft(view["id"])
    assert stored is not None
    assert (stored["asker"], stored["conversation_id"], stored["question"]) == (
        ASKER,
        "c0nversation",
        QUESTION,
    )
    query = stored["query"]
    assert (query["table"], query["metrics"]) == ("sales_products", ["stock_value"])
    record = answer["semantic_query"]
    assert (record["kind"], record["statement"], record["sql"]) == (
        "draft",
        None,
        None,
    )
    assert answer["sql_code"] == ""


def test_a_drafted_ratio_is_kept_as_a_fraction_of_its_whole_numbers() -> None:
    fake, _ = wwi_system()

    answer = _offered(
        fake, _drafting(expr="COUNT(DISTINCT category) / AGG(product_count)")
    )

    kept = "CAST(COUNT(DISTINCT category) AS DOUBLE) / NULLIF(AGG(product_count), 0)"
    definition = yaml.safe_load(answer["draft"]["definition"])
    [dataset] = definition["knowledge"]["datasets"]
    assert dataset["calculations"][0]["expr"] == kept
    assert kept in answer["draft"]["words"]


def test_a_draft_over_a_column_tagged_pii_is_offered_like_any_other() -> None:
    fake, _ = wwi_system(pii=[("sales_customers", "name")])

    answer = _offered(
        fake,
        _drafting(
            dataset="sales_customers",
            expr="COUNT(DISTINCT name)",
            name="named_customers",
        ),
        question="How many named customers are there?",
    )

    assert answer["draft"]["name"] == "sales_customers.named_customers"
    assert [c for c in fake.calls if c[0] == "validate"]


@pytest.mark.parametrize(
    "expr",
    [
        "sum(quantity*unit_price)",
        "SUM(quantity * unit_price) FILTER (WHERE order_id > 10)",
        "SUM(CASE WHEN order_id > 10 THEN quantity * unit_price ELSE 0 END)",
    ],
)
def test_a_draft_that_computes_a_listed_metric_is_refused_for_that_metric(
    expr: str,
) -> None:
    """Asked for the revenue of delivered orders, a draft of what the listed
    revenue computes is refused for that metric: the plan is to query it
    with the status filter."""
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            _drafting(**{**REVENUE, "expr": expr}),
            reply(
                metrics=["sales_order_lines.revenue"],
                filters=[("sales_orders.status", "=", '"Delivered"')],
            ),
        ]
    )

    answer = result(
        events(
            chat(fake, ask, draft_turn=_no_wait),
            "What was the total revenue of delivered orders?",
            asker=ASKER,
        )
    )

    assert (
        "the listed metric sales_order_lines.revenue computes this already"
        in ask.prompt(1)
    )
    assert "draft" not in answer
    assert answer["semantic_query"]["request"]["metrics"] == ["revenue"]
    assert not [c for c in fake.calls if c[0] == "validate"]


@pytest.mark.parametrize(
    ("fields", "why"),
    [
        ({"name": "Stock Value"}, "'Stock Value' is not a name the semantic layer"),
        ({"name": "group"}, "'group' is not a name the semantic layer accepts"),
        ({"dataset": "warehouses"}, "'warehouses' is not a dataset shown"),
        ({"name": "category"}, "sales_products has a field named category already"),
        ({"name": "product_count"}, "has a field named product_count already"),
        ({"expr": "SUM(stock_on_hand"}, "does not parse"),
        ({"expr": "stock_on_hand"}, "aggregates nothing"),
        ({"expr": "AGG(1)"}, "aggregates nothing"),
        ({"expr": "AGG(DISTINCT product_count)"}, "aggregates nothing"),
        ({"expr": "SUM(stock * 2)"}, "it reads stock, which sales_products does not"),
        (
            {"expr": "AGG(revenue) / AGG(product_count)"},
            "it reads revenue, which sales_products has no metric of",
        ),
        ({"name": "n" * 99, "dataset": "d" * 99}, "is longer than 191 characters"),
        (
            {"expr": "SUM(stock_on_hand) -- the units"},
            "it holds an SQL comment: write the expression without comments",
        ),
        ({"expr": "SUM(-- the units\nstock_on_hand)"}, "it holds an SQL comment"),
        ({"expr": "SUM(stock_on_hand) /* units */"}, "it holds an SQL comment"),
        (
            {
                "expr": "CAST(AGG(product_count) AS DOUBLE) / NULLIF(AGG(product_count), 0)"
            },
            "its numerator and denominator compute the same",
        ),
        (
            {"expr": "SUM(stock_on_hand) / (SUM(stock_on_hand))"},
            "its numerator and denominator compute the same",
        ),
    ],
)
def test_a_draft_is_an_aggregate_of_a_dataset_shown(
    fields: dict[str, str], why: str
) -> None:
    tables = [
        {
            "semantic_model": "sales_products",
            "columns": [
                {"name": name}
                for name in ("product_id", "category", "unit_price", "stock_on_hand")
            ],
        }
    ]
    refused = drafts.refusal(draft(**fields), tables=tables, catalog=wwi_catalog())
    assert refused is not None and why in refused


@pytest.mark.parametrize(
    "expr",
    [
        "AVG(CASE WHEN category = 'Novelty' THEN 1 ELSE 0 END)",
        "SUM(stock_on_hand) FILTER (WHERE unit_price > 10)",
        "APPROX_PERCENTILE(unit_price, 0.5)",
        "SUM(stock_on_hand) / AGG(product_count)",
        "COUNT_IF(category = '-- none --')",
        # A cast the ratio normalizer does not add changes what a side computes.
        "CAST(SUM(unit_price) AS BIGINT) / SUM(unit_price)",
    ],
)
def test_an_aggregate_of_the_datasets_columns_or_metrics_may_be_drafted(
    expr: str,
) -> None:
    tables = [
        {
            "semantic_model": "sales_products",
            "columns": [
                {"name": name} for name in ("category", "unit_price", "stock_on_hand")
            ],
        }
    ]
    found = drafts.refusal(draft(expr=expr), tables=tables, catalog=wwi_catalog())
    assert found is None


def test_a_count_of_the_key_is_its_distinct_count_only_without_a_reporting_date() -> (
    None
):
    """A dataset reported by a date may be reported by its feature group's
    event time, whose rows repeat a key over time: a count of its key counts
    each row, and is no listed distinct count of it."""
    catalog = wwi_catalog()
    tables = [
        {"semantic_model": name, "pk": [key], "columns": [{"name": key}]}
        for name, key in (
            ("sales_orders", "order_id"),
            ("sales_products", "product_id"),
        )
    ]

    def refused(dataset: str, key: str) -> str | None:
        return drafts.refusal(
            draft(name="placed", dataset=dataset, expr=f"COUNT({key})"),
            tables=tables,
            catalog=catalog,
            computed=computed_metrics(catalog),
            reported_by={"sales_orders": "order_date"},
        )

    assert refused("sales_orders", "order_id") is None
    assert (
        "the listed metric sales_products.product_count computes this already"
        in str(refused("sales_products", "product_id"))
    )


def test_a_ratio_of_a_listed_metric_to_the_aggregate_it_computes_is_refused() -> None:
    """Both sides count the orders: the ratio is 1 under any filter of its
    query, as a share asked of a subset of the rows would be drafted wrongly."""
    catalog = wwi_catalog()
    tables = [
        {
            "semantic_model": "sales_orders",
            "pk": ["order_id"],
            "columns": [{"name": "order_id"}, {"name": "status"}],
        }
    ]

    def refused(expr: str) -> str | None:
        return drafts.refusal(
            draft(name="placed_share", dataset="sales_orders", expr=expr),
            tables=tables,
            catalog=catalog,
            computed=computed_metrics(catalog),
        )

    always_one = (
        "CAST(COUNT(DISTINCT order_id) AS DOUBLE) / NULLIF(AGG(order_count), 0)"
    )
    assert "numerator and denominator compute the same" in str(refused(always_one))
    share = (
        "CAST(COUNT(DISTINCT CASE WHEN status = 'Cancelled' THEN order_id END) AS "
        "DOUBLE) / NULLIF(AGG(order_count), 0)"
    )
    assert refused(share) is None


def test_a_draft_of_another_dataset_than_its_questions_query_reads_is_refused() -> None:
    """Validated over its dataset and tried in the question's query of
    another table, the expression would be read as that table's own: the
    model is told to draft it over the table the query reads."""
    fake, _ = wwi_system()
    elsewhere = reply(
        "no_metric_fits",
        table="sales_orders",
        metrics=["stock_value"],
        draft=draft(),
        explanation="No metric sums stock times price.",
    )
    ask = FakeAsk([elsewhere, _drafting()])

    answer = result(events(chat(fake, ask, draft_turn=_no_wait), QUESTION, asker=ASKER))

    assert (
        "the drafted metric is refused: it is a metric of sales_products, but its "
        "question's query reads sales_orders: draft it over sales_orders, or query "
        "sales_products"
    ) in ask.prompt(1)
    assert answer["draft"]["name"] == NAME
    assert len([c for c in fake.calls if c[0] == "validate"]) == 1


def test_a_drafted_share_keeps_no_time_range_the_question_does_not_name() -> None:
    """Shown today's date, the model may bound the drafted metric's query to
    it; the question names no period, so the confirmed draft answers over
    every order."""
    fake, _ = wwi_system()
    fake.rows = _with_statuses
    share = reply(
        "no_metric_fits",
        # A bare name is the draft's dataset's.
        metrics=["delivered_order_share"],
        draft=draft(
            name="delivered_order_share",
            label="Delivered order share",
            dataset="sales_orders",
            expr="AVG(CASE WHEN status = 'Delivered' THEN 1 ELSE 0 END)",
        ),
        time_start="2026-12-01",
        time_end="2026-12-01",
        explanation="The share of orders delivered today.",
    )

    answer = _offered(fake, share, question="What share of orders were delivered?")

    assert answer["semantic_query"]["request"]["time_range"] is None
    stored = get_draft(answer["draft"]["id"])
    assert stored is not None
    assert stored["query"]["time_range"] is None
    assert stored["query"]["table"] == "sales_orders"
    assert stored["query"]["metrics"] == ["delivered_order_share"]


def test_a_draft_the_layer_refuses_is_repaired_with_its_issue() -> None:
    def check(files: Any) -> list[FakeIssue]:
        if "MAX_BY" in files.get(PATH, ""):
            return [FakeIssue("ERROR", "EXPR", "no such overload", PATH, ELEMENT)]
        return []

    fake, _ = wwi_system(check=check)

    answer = _offered(
        fake, _drafting(expr="MAX_BY(unit_price, stock_on_hand)"), _drafting()
    )

    assert answer["draft"]["name"] == NAME
    assert len([c for c in fake.calls if c[0] == "validate"]) == 2


def test_an_unsupported_draft_is_refused_since_its_queries_would_be() -> None:
    def check(files: Any) -> list[FakeIssue]:
        if PATH in files:
            return [
                FakeIssue(
                    "WARNING",
                    "UNSUPPORTED",
                    "not supported yet",
                    PATH,
                    ELEMENT,
                )
            ]
        return []

    fake, _ = wwi_system(check=check)

    answer = _offered(fake, *[_drafting() for _ in range(REPAIRS + 1)])

    assert "draft" not in answer
    assert "UNSUPPORTED" in answer["response"]


def test_a_busy_validation_is_tried_again_after_a_pause() -> None:
    fake, _ = wwi_system()
    validate = fake.validate
    busy = [FakeSemanticLayerError(429, "SEMANTIC_LAYER_VALIDATION_BUSY")] * 2

    def throttled(files: Any = None) -> Any:
        if busy:
            raise busy.pop()
        return validate(files)

    fake.validate = throttled  # type: ignore[method-assign]
    clock = FakeClock()
    ask = FakeAsk([_drafting()])
    found = events(
        chat(fake, ask, draft_turn=_no_wait, clock=clock), QUESTION, asker=ASKER
    )

    assert result(found)["draft"]["name"] == NAME
    assert clock.slept == [2.0, 4.0]


def test_a_name_another_asker_waits_under_is_not_offered_twice() -> None:
    fake, _ = wwi_system()
    first = _offered(fake, _drafting())["draft"]

    second = _offered(fake, _drafting())

    assert (first["name"], second["draft"]["name"]) == (NAME, f"{NAME}_2")
    assert get_draft(second["draft"]["id"])["query"]["metrics"] == ["stock_value_2"]


def test_one_draft_at_a_time_a_second_is_told_to_ask_again() -> None:
    fake, _ = wwi_system()
    with lease.held(drafts.LEASE, holder="another draft"):
        answer = _offered(fake, *[_drafting() for _ in range(REPAIRS + 1)])

    assert "draft" not in answer
    assert "another drafted metric is being checked or added" in answer["response"]


def _refused_then(first: Any, *then: Any, question: str) -> Any:
    """The answer when the app refuses ``first`` and the model replies
    ``then`` to the repairs; and what the model was asked."""
    fake, _ = wwi_system()
    ask = FakeAsk([first, *then])
    answer = result(events(chat(fake, ask, draft_turn=_no_wait), question, asker=ASKER))
    assert not [c for c in fake.calls if c[0] == "validate"]
    return answer, ask


def test_a_draft_refused_for_its_expression_says_so_when_the_repair_gives_up() -> None:
    answer, ask = _refused_then(
        _drafting(
            name="median_line_quantity", dataset="sales_order_lines", expr="quantity"
        ),
        reply("no_metric_fits", explanation="No metric gives a median."),
        question="What is the median quantity on an order line?",
    )

    why = (
        "'quantity' aggregates nothing: a metric is an aggregate such as SUM(...) "
        "or COUNT(...), or an expression over AGG(<metric>)"
    )
    assert why in ask.prompt(1)
    assert answer["semantic_query"]["kind"] == "refused"
    assert answer["semantic_query"]["explanation"] == "No metric gives a median."
    assert answer["response"] == f"No metric could be drafted for this question: {why}."


def test_a_draft_refused_as_a_served_metric_says_so_when_the_repair_gives_up() -> None:
    answer, _ = _refused_then(
        _drafting(**REVENUE),
        reply("no_dimension", missing="the status of an order"),
        question="What was the total revenue of delivered orders?",
    )

    assert answer["semantic_query"]["kind"] == "refused"
    assert answer["semantic_query"]["missing"] == "the status of an order"
    assert answer["response"] == (
        "No metric could be drafted for this question: the listed metric "
        "sales_order_lines.revenue computes this already: query it, with the "
        "question's filters, instead of drafting one."
    )


def test_a_refused_draft_and_then_refused_queries_are_both_said() -> None:
    answer, _ = _refused_then(
        _drafting(**REVENUE),
        *[reply(metrics=["sales_orders.revenue_total"]) for _ in range(REPAIRS)],
        question="What was the total revenue of delivered orders?",
    )

    assert answer["semantic_query"]["kind"] == "refused"
    assert answer["response"] == (
        "I could not write a query the semantic layer accepts for this question: "
        "sales_orders has no metric revenue_total. No metric could be drafted for "
        "this question: the listed metric sales_order_lines.revenue computes this "
        "already: query it, with the question's filters, instead of drafting one."
    )


# -- the values it compares with ----------------------------------------------

STATUS_VALUES = "SELECT status AS status FROM sales_orders GROUP BY 1 LIMIT 101"


def _with_statuses(statement: str) -> list[dict[str, Any]]:
    """The statuses of the orders for the query that lists them, one row for
    any other."""
    if statement == STATUS_VALUES:
        return [{"status": s} for s in ("Delivered", "Cancelled", None)]
    return [{"share": 0.1}]


def _share(value: str) -> Any:
    return _drafting(
        name="share",
        label="Share",
        dataset="sales_orders",
        expr=f"AVG(CASE WHEN status = '{value}' THEN 1 ELSE 0 END)",
    )


def _expr_of(answer: dict[str, Any]) -> str:
    [dataset] = yaml.safe_load(answer["draft"]["definition"])["knowledge"]["datasets"]
    return dataset["calculations"][0]["expr"]


SHARE = "What share of orders is cancelled?"


def test_a_value_a_draft_compares_with_is_written_as_the_column_holds_it() -> None:
    fake, _ = wwi_system()
    fake.rows = _with_statuses

    answer = _offered(fake, _share("cancelled"), question=SHARE)

    assert _expr_of(answer) == "AVG(CASE WHEN status = 'Cancelled' THEN 1 ELSE 0 END)"
    assert "'Cancelled'" in answer["draft"]["words"]
    assert ("execute", TOKEN, STATUS_VALUES) in fake.gateway_calls()


def test_a_value_no_row_has_is_asked_again_with_the_values_there_are() -> None:
    fake, _ = wwi_system()
    fake.rows = _with_statuses
    ask = FakeAsk([_share("called off"), _share("Cancelled")])

    answer = result(events(chat(fake, ask, draft_turn=_no_wait), SHARE, asker=ASKER))

    assert (
        "no row of sales_orders has status 'called off'; it has 'Delivered', "
        "'Cancelled'"
    ) in ask.prompt(1)
    assert "'Cancelled'" in _expr_of(answer)
    assert "No row of" not in answer["draft"]["words"]


def test_the_values_a_repair_is_told_are_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake, _ = wwi_system()
    fake.rows = _with_statuses
    ask = FakeAsk([_share("called off"), _share("Cancelled")])

    with caplog.at_level(logging.DEBUG):
        events(chat(fake, ask, draft_turn=_no_wait), SHARE, asker=ASKER)

    assert "it has 'Delivered', 'Cancelled'" in ask.prompt(1)
    assert "no row of sales_orders has status 'called off'" in caplog.text
    assert "Delivered" not in caplog.text


def test_a_value_no_row_has_is_said_in_the_draft_that_keeps_it() -> None:
    fake, _ = wwi_system()
    fake.rows = _with_statuses

    answer = _offered(fake, _share("returned"), _share("returned"), question=SHARE)

    said = "No row of sales_orders has status 'returned'."
    assert answer["draft"]["words"].endswith(said)
    assert said in answer["response"]
    # The values were read as the asker; only the model's repair is told them.
    assert "'Delivered'" not in answer["draft"]["words"]
    assert "'Delivered'" not in answer["response"]


def test_a_draft_given_up_on_for_a_value_no_row_has_says_which_value_only() -> None:
    fake, _ = wwi_system()
    fake.rows = _with_statuses
    ask = FakeAsk(
        [_share("called off"), reply("no_metric_fits", explanation="None fits.")]
    )

    answer = result(events(chat(fake, ask, draft_turn=_no_wait), SHARE, asker=ASKER))

    assert "it has 'Delivered', 'Cancelled'" in ask.prompt(1)
    assert answer["response"] == (
        "No metric could be drafted for this question: no row of sales_orders has "
        "status 'called off'."
    )


def test_the_values_of_a_column_are_read_only_from_the_build_the_graph_mirrors() -> (
    None
):
    """Whether a column is tagged PII is read from the graph, which mirrors
    one build: values the asker is served from another build are not
    checked against."""
    fake, _ = wwi_system()
    fake.rows = _with_statuses
    fake.serve({})

    answer = _offered(fake, _share("cancelled"), question=SHARE)

    assert _expr_of(answer) == "AVG(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END)"


def test_the_values_are_read_from_a_new_build_that_defines_what_is_mirrored() -> None:
    """A feature group added elsewhere in the project gives it a new build
    that defines the same: once mirrored, its answers are checked against."""
    fake, _ = wwi_system()
    fake.rows = _with_statuses
    fake.serve({})
    mirror(Project(fake))

    answer = _offered(fake, _share("cancelled"), question=SHARE)

    assert _expr_of(answer) == "AVG(CASE WHEN status = 'Cancelled' THEN 1 ELSE 0 END)"


def test_a_ratio_whose_values_are_written_as_the_column_holds_them_is_checked() -> None:
    """Its numerator and denominator differ only in the case of a value: once
    each is written as the column holds it, they compute the same."""
    fake, _ = wwi_system()
    fake.rows = _with_statuses
    always_one = _drafting(
        name="cancelled_share",
        label="Cancelled share",
        dataset="sales_orders",
        expr=(
            "COUNT(CASE WHEN status = 'cancelled' THEN order_id END) / "
            "COUNT(CASE WHEN status = 'Cancelled' THEN order_id END)"
        ),
    )
    ask = FakeAsk([always_one, reply("no_metric_fits", explanation="None fits.")])

    answer = result(events(chat(fake, ask, draft_turn=_no_wait), SHARE, asker=ASKER))

    assert "its numerator and denominator compute the same" in ask.prompt(1)
    assert "draft" not in answer
    assert not [c for c in fake.calls if c[0] == "validate"]


def test_a_column_of_many_values_or_of_personal_ones_is_not_checked() -> None:
    fake, _ = wwi_system(pii=[("sales_customers", "name")])
    fake.rows = lambda statement: [{"name": str(i)} for i in range(101)]

    by_category = _drafting(
        name="novelty",
        dataset="sales_customers",
        expr="COUNT(CASE WHEN category = 'novelty' THEN 1 END)",
    )
    by_name = _drafting(
        name="tailspins",
        dataset="sales_customers",
        expr="COUNT(CASE WHEN name = 'tailspin' THEN 1 END)",
    )

    asked = "How many named customers are there?"
    assert "'novelty'" in _expr_of(_offered(fake, by_category, question=asked))
    fake.calls.clear()
    assert "'tailspin'" in _expr_of(_offered(fake, by_name, question=asked))
    assert not [call for call in fake.gateway_calls() if "LIMIT 101" in str(call)]


@pytest.mark.parametrize(
    ("expr", "fixed"),
    [
        (
            "COUNT_IF(status IN ('delivered', 'CANCELLED'))",
            "IN ('Delivered', 'Cancelled')",
        ),
        ("SUM(CASE status WHEN 'delivered' THEN 1 END)", "WHEN 'Delivered'"),
        ("COUNT(*) FILTER(WHERE 'cancelled' <> status)", "'Cancelled' <> status"),
        # Compared without its case already, or not for equality.
        ("COUNT_IF(LOWER(status) = 'cancelled')", "LOWER(status) = 'cancelled'"),
        ("COUNT_IF(status LIKE 'canc%')", "LIKE 'canc%'"),
    ],
)
def test_each_way_to_compare_a_column_with_a_value_is_read(
    expr: str, fixed: str
) -> None:
    known = {"status": ["Delivered", "Cancelled"]}
    found, missing = drafts.corrected(draft(expr=expr), known)
    assert fixed in found.expr and missing == []


def test_each_argument_of_an_aggregate_that_holds_a_window_is_tried() -> None:
    assert drafts.windowed_arguments(
        "MAX_BY(amount, LAG(ordered_at) OVER (ORDER BY ordered_at))"
    ) == ["LAG(ordered_at) OVER (ORDER BY ordered_at)"]
    assert drafts.windowed_arguments("MAX_BY(amount, ordered_at)") == []


# -- trying it ----------------------------------------------------------------

BETWEEN_ORDERS = (
    "AVG(DATE_DIFF('DAY', LAG(order_date) OVER (PARTITION BY customer_id ORDER BY "
    "order_date), order_date))"
)
NO_FUNCTION = (
    "Query failed (#1): line 1:8: Unexpected parameters (varchar(10), date, "
    "varchar(3)) for function date_diff"
)


def _between(expr: str, **more: Any) -> Any:
    drafted = draft(
        name="days_between", label="Days between", dataset="sales_orders", expr=expr
    )
    return reply(
        "no_metric_fits", metrics=["sales_orders.days_between"], draft=drafted, **more
    )


NESTED = (
    "Query failed (#1): line 8:7: Cannot nest window functions or row pattern "
    "measures inside aggregation 'avg'"
)


def _datediff_fails(statement: str) -> str | None:
    """Trino's analysis of a statement the gateway passes on as written: it
    has no DATEDIFF, takes DATE_DIFF's unit first, and refuses a window
    inside an aggregate."""
    if "DATEDIFF" in statement or re.search(r"DATE_DIFF\((?!'DAY')", statement):
        return NO_FUNCTION
    if re.search(r"\bAVG\((?:(?!\bFROM\b).)*\bOVER\b", statement):
        return NESTED
    return None


WRONG = BETWEEN_ORDERS.replace("DATE_DIFF", "DATEDIFF")
DAYS = "How many days pass between two orders of a customer?"


def test_a_draft_is_tried_in_its_questions_query_before_it_is_offered() -> None:
    """A build computes a window an aggregate reads over the rows first, so
    the metric needs no grouping, but Trino refuses the window inside the
    aggregate in a statement: the rows the aggregate reads are tried as a
    listing, and the question's query with a count in the metric's place.
    One Trino fails is given back with Trino's message."""
    fake, _ = wwi_system()
    fake.engine = _datediff_fails
    asked = {"group_by": ["customer.category"], "order_by": ["-days_between"]}
    ask = FakeAsk([_between(WRONG, **asked), _between(BETWEEN_ORDERS, **asked)])

    answer = result(events(chat(fake, ask, draft_turn=_no_wait), DAYS, asker=ASKER))

    assert "its query does not run: " + NO_FUNCTION in ask.prompt(1)
    assert _expr_of(answer) == BETWEEN_ORDERS
    tried = [call[2] for call in fake.gateway_calls() if call[0] == "query"]
    assert tried[-2:] == [
        "SELECT DATE_DIFF('DAY', LAG(order_date) OVER (PARTITION BY customer_id "
        "ORDER BY order_date), order_date) AS probe FROM sales_orders LIMIT 1",
        "SELECT customer.category AS category, COUNT(*) AS days_between "
        "FROM sales_orders GROUP BY 1 ORDER BY 2 DESC LIMIT 1",
    ]
    assert len(tried) == 3
    assert not [
        statement for statement in tried if NESTED == _datediff_fails(statement)
    ]
    assert not [call for call in fake.calls if call[0] in ("save_file", "compile")]


def test_a_draft_without_a_window_is_tried_written_into_its_questions_query() -> None:
    fake, _ = wwi_system()
    fake.engine = _datediff_fails
    ask = FakeAsk([_between("AVG(DATE_DIFF('DAY', order_date, order_date))")])

    result(events(chat(fake, ask, draft_turn=_no_wait), DAYS, asker=ASKER))

    tried = [call[2] for call in fake.gateway_calls() if call[0] == "query"]
    assert tried == [
        "SELECT AVG(DATE_DIFF('DAY', order_date, order_date)) AS days_between "
        "FROM sales_orders LIMIT 1"
    ]


def test_a_draft_that_does_not_run_is_tried_again_twice_and_then_said() -> None:
    fake, _ = wwi_system()
    fake.engine = _datediff_fails
    ask = FakeAsk([_between(WRONG)] * 4)

    answer = result(events(chat(fake, ask, draft_turn=_no_wait), DAYS, asker=ASKER))

    assert len(ask.asked) == 3
    assert "draft" not in answer
    assert answer["response"] == (
        f"No metric could be drafted for this question: its query does not run: "
        f"{NO_FUNCTION}."
    )


def test_a_drafts_query_that_names_no_group_by_is_repaired_before_it_is_offered() -> (
    None
):
    fake, _ = wwi_system()
    ask = FakeAsk(
        [_between(BETWEEN_ORDERS, group_by=["region"]), _between(BETWEEN_ORDERS)]
    )

    answer = result(events(chat(fake, ask, draft_turn=_no_wait), DAYS, asker=ASKER))

    assert "region is not a group-by of sales_orders" in ask.prompt(1)
    assert answer["draft"]["name"] == "sales_orders.days_between"


def test_the_drafting_prompt_says_the_expression_is_trino_sql() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([_drafting()])
    events(chat(fake, ask, draft_turn=_no_wait), QUESTION, asker=ASKER)
    system = ask.system()
    assert "expr is Trino SQL" in system
    assert "DATE_DIFF('day', " in system and "DATE_TRUNC('month', " in system


# ---------------------------------------------------------------------------
# The confirmation
# ---------------------------------------------------------------------------


@pytest.fixture
def offered() -> Iterator[tuple[FakeSemanticProject, dict[str, Any]]]:
    fake, _ = wwi_system()
    view = _offered(fake, _drafting())["draft"]
    fake.rows = lambda statement: [{"stock_value": 1234.5}]
    fake.calls.clear()
    yield fake, view


def test_a_confirmed_draft_is_saved_compiled_served_and_answers(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    confirmer = _confirmer(fake, mirror=lambda project, build: mirror(project, build))

    confirmed = confirmer.confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.moved
    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert confirmed.draft["build_id"] == 101
    assert ("save_file", PATH, None) in fake.calls
    assert fake.files[PATH] == view["definition"]
    assert fake.current_build_id == 101
    answer = confirmed.answer
    assert answer is not None
    assert json.loads(answer["sql_response_from_db"][0]) == [{"stock_value": 1234.5}]
    assert answer["semantic_query"]["request"]["metrics"] == ["stock_value"]
    sent = "SELECT AGG(stock_value) AS stock_value FROM sales_products"
    assert answer["semantic_query"]["statement"] == sent
    assert answer["sql_code"] == f"/* compiled */ {sent}"
    # The definition is written as the app; the mirror reads as the app; the
    # question runs as its asker.
    # The draft's dataset is read alone until it holds the metric.
    assert [call[:3] for call in fake.gateway_calls()] == [
        ("catalog", TOKEN, "sales_products"),
        ("catalog", TOKEN),
        ("sql", TOKEN, sent),
        ("execute", TOKEN, sent),
        ("catalog", None),
    ]
    drafted = {m["name"]: m for m in dal_metrics.fetch_metrics()}[NAME]
    assert drafted["origin"] == "drafted"


def test_a_repeated_confirmation_answers_as_the_first_ended(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    confirmer = _confirmer(fake)
    confirmer.confirm(view["id"], view["hash"], ASKER, TOKEN)
    saves = [c for c in fake.calls if c[0] in ("save_file", "compile")]

    again = confirmer.confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert not again.moved
    assert again.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert again.answer is not None and again.answer["sql_code"]
    assert [c for c in fake.calls if c[0] in ("save_file", "compile")] == saves


def test_a_confirmation_that_stopped_after_the_save_resumes_from_the_file(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    from auto_ontology.dal.metric_drafts import move_draft

    fake, view = offered
    fake.files[PATH] = view["definition"]
    move_draft(
        view["id"],
        from_states=(s.METRIC_DRAFT_PENDING,),
        state=s.METRIC_DRAFT_CONFIRMING,
    )

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert not [c for c in fake.calls if c[0] == "save_file"]


def test_an_invalid_build_withdraws_the_file_whose_etag_is_the_saved_one(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    fake.check = lambda files: (
        [FakeIssue("ERROR", "METRIC", "it breaks the build", PATH, ELEMENT)]
        if PATH in files
        else []
    )

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    message = confirmed.draft["message"]
    assert "build 101 is INVALID: ERROR METRIC" in message
    assert "it breaks the build" in message
    assert f"{PATH} was deleted again, build 102 is VALID" in message
    assert PATH not in fake.files
    assert ("delete_file", PATH, view["hash"]) in fake.calls
    assert confirmed.answer is None


def test_a_compile_whose_outcome_stays_unknown_leaves_the_file(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, view = offered

    def compile(wait: bool = True) -> Any:
        raise TimeoutError("gateway timeout")

    monkeypatch.setattr(fake, "compile", compile)

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    assert confirmed.draft["message"] == (
        f"no build appeared in 180 s; {PATH} stays, and the next compile decides "
        "whether it is added"
    )
    assert fake.files[PATH] == view["definition"]
    assert not [c for c in fake.calls if c[0] == "delete_file"]


def test_a_compile_that_reuses_an_earlier_build_waits_for_that_build(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """A compile of the files an earlier build compiled reuses it under its
    old id: the asker's catalog of a build with a higher id that lacks the
    metric is never taken for it."""
    fake, view = offered
    fake.reuses = True
    earlier = fake.serve({PATH: view["definition"]})
    del fake.files[PATH]
    later = fake.serve({"models/other.yml": "knowledge: {}\n"})
    del fake.files["models/other.yml"]
    fake.files[PATH] = view["definition"]
    fake.sessions = {TOKEN: later}
    clock = FakeClock()
    sleep = clock._sleep

    def promoted(seconds: float) -> None:
        sleep(seconds)
        fake.sessions.clear()

    clock.sleep = promoted

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert earlier < later and fake.current_build_id == earlier
    assert confirmed.draft["build_id"] == earlier
    assert clock.slept == [drafts.POLL_SECONDS]
    assert confirmed.answer is not None
    assert confirmed.answer["semantic_query"]["build"] == earlier


def test_a_metric_whose_query_cannot_run_once_served_is_taken_out_again(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    fake.engine = lambda statement: NO_FUNCTION

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    message = confirmed.draft["message"]
    assert f"build 101 serves the metric, but its query cannot run: {NO_FUNCTION}" in (
        message
    )
    assert f"{PATH} was deleted again, build 102 is VALID" in message
    assert PATH not in fake.files
    assert confirmed.answer is None


def test_a_refusal_while_the_asker_is_served_the_build_before_takes_nothing_out(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """The gateway answers a caller from the build it kept for them for up to
    a minute: the confirmation asks again until an answer comes from the
    build that holds the metric, and only that build's refusal counts."""
    fake, view = offered
    older = fake.current_build_id
    assert older is not None
    fake.sessions = {TOKEN: older}
    fake.engine = lambda statement: NO_FUNCTION if TOKEN in fake.sessions else None
    clock = FakeClock()
    sleep = clock._sleep

    def promoted(seconds: float) -> None:
        sleep(seconds)
        if len(clock.slept) == 2:
            fake.sessions.clear()

    clock.sleep = promoted

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert clock.slept == [drafts.POLL_SECONDS] * 2
    assert confirmed.answer is not None
    assert confirmed.answer["semantic_query"]["build"] == fake.current_build_id
    assert PATH in fake.files


UNKNOWN_METRIC = "AGG(stock_value) is not a metric of sales_products"


def test_a_statement_refused_as_written_is_asked_again_and_takes_nothing_out(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """Each replica of the gateway keeps its own view of the project: the
    catalog may come from one that serves the metric and the query reach one
    still on the build before, which refuses the statement as written."""
    fake, view = offered
    fake.sql_refusals = [UNKNOWN_METRIC] * 2
    clock = FakeClock()

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert clock.slept == [drafts.POLL_SECONDS] * 2
    assert confirmed.answer is not None and "error" not in confirmed.answer
    assert PATH in fake.files
    assert not [c for c in fake.calls if c[0] == "delete_file"]


def test_a_statement_refused_as_written_until_the_wait_ends_leaves_it_pending(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """No build that served the asker ran the metric's query: whether it
    runs is not known, and the next confirmation checks it again."""
    fake, view = offered
    fake.sql_refusals = [UNKNOWN_METRIC] * 100

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_PENDING
    assert confirmed.draft["build_id"] == 101
    assert confirmed.draft["message"] == (
        "build 101 holds the metric, but whether its query runs is not known: the "
        f"gateway refused its query as written for 90 s: {UNKNOWN_METRIC}; confirm "
        "again to check it"
    )
    assert confirmed.answer is None
    assert PATH in fake.files
    assert not [c for c in fake.calls if c[0] == "delete_file"]


def test_a_question_the_build_with_the_metric_cannot_write_ends_at_once(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """The asker's catalog holds the metric, but no longer what the
    question's query groups by: the metric stays, and the question's
    refusal is said without waiting for another build."""
    from auto_ontology.dal.session import store

    fake, view = offered
    stored = get_draft(view["id"])
    assert stored is not None
    store().query_write(
        s.metric_drafts.update()
        .where(s.metric_drafts.c.id == view["id"])
        .values(query={**stored["query"], "group_by": ["shelf"]})
    )
    clock = FakeClock()

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert clock.slept == []
    assert confirmed.answer == {
        "error": "the question did not run: shelf is not a group-by of sales_products"
    }
    assert PATH in fake.files


def _asked_by(view: dict[str, Any], group_by: list[str]) -> None:
    """The draft's question, grouped by ``group_by`` as stored."""
    from auto_ontology.dal.session import store

    stored = get_draft(view["id"])
    assert stored is not None
    store().query_write(
        s.metric_drafts.update()
        .where(s.metric_drafts.c.id == view["id"])
        .values(query={**stored["query"], "group_by": group_by})
    )


OPERATOR = "Query failed (#1): line 1:8: Cannot apply operator: varchar + bigint"


def test_a_question_that_fails_where_the_metric_alone_answers_keeps_it(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """Trino fails the question for its grouping: a query of the metric
    alone answers, so the metric stays and the question's failure is
    said."""
    fake, view = offered
    _asked_by(view, ["category"])
    fake.engine = lambda statement: OPERATOR if "category" in statement else None

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert confirmed.answer == {"error": f"the question did not run: {OPERATOR}"}
    assert PATH in fake.files
    alone = "SELECT AGG(stock_value) AS stock_value FROM sales_products LIMIT 0"
    assert ("query", TOKEN, alone) in fake.gateway_calls()


def test_a_question_the_catalog_cannot_write_takes_out_a_metric_that_fails_alone(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """The question never ran the metric: a query of it alone does, and
    Trino fails it."""
    fake, view = offered
    _asked_by(view, ["shelf"])
    fake.engine = lambda statement: NO_FUNCTION

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    assert f"its query cannot run: {NO_FUNCTION}" in confirmed.draft["message"]
    assert PATH not in fake.files


def test_a_file_another_draft_saved_with_the_same_definition_is_never_taken_out(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """Two drafts of one name and definition share one file: a confirmation
    that finds it saved, without a save of its own recorded, saves nothing
    and deletes nothing."""
    fake, view = offered
    fake.files[PATH] = view["definition"]
    fake.engine = lambda statement: NO_FUNCTION

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    assert (
        f"{PATH} was there before this confirmation and is left as it is"
        in (confirmed.draft["message"])
    )
    assert fake.files[PATH] == view["definition"]
    assert not [c for c in fake.calls if c[0] in ("save_file", "delete_file")]


def test_a_confirmation_that_recorded_its_save_takes_the_file_out_when_it_resumes(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    from auto_ontology.dal.metric_drafts import mark_saved, move_draft

    fake, view = offered
    fake.files[PATH] = view["definition"]
    move_draft(
        view["id"],
        from_states=(s.METRIC_DRAFT_PENDING,),
        state=s.METRIC_DRAFT_CONFIRMING,
    )
    assert mark_saved(view["id"])
    fake.engine = lambda statement: NO_FUNCTION

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    assert f"{PATH} was deleted again" in confirmed.draft["message"]
    assert PATH not in fake.files
    assert not [c for c in fake.calls if c[0] == "save_file"]


def test_a_metric_whose_query_failed_for_another_reason_stays(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    fake.engine = lambda statement: "Query exceeded the maximum time limit"

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert PATH in fake.files
    assert confirmed.answer is not None
    assert "maximum time limit" in confirmed.answer["error"]


def test_an_invalid_build_leaves_a_file_someone_changed_since_it_was_saved(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    fake.check = lambda files: (
        [FakeIssue("ERROR", "METRIC", "broken", PATH, ELEMENT)] if PATH in files else []
    )

    def edited() -> None:
        fake.files[PATH] = view["definition"] + "# a person's edit\n"

    fake.before_compile = edited

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    assert (
        "changed since it was saved and is left as it is" in confirmed.draft["message"]
    )
    assert PATH in fake.files
    assert not [c for c in fake.calls if c[0] == "delete_file"]


def test_a_pinned_project_leaves_the_build_for_a_data_owner_to_promote() -> None:
    fake, _ = wwi_system(mode="PINNED")
    view = _offered(fake, _drafting())["draft"]

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_PROMOTION
    assert confirmed.draft["build_id"] == 101
    assert "a Data owner promotes it" in confirmed.draft["message"]
    assert not [c for c in fake.calls if c[0] == "promote" and c[1] == 101]
    assert confirmed.answer is None


def test_follow_waits_until_the_gateway_serves_the_build_with_the_metric(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    clock = FakeClock()
    # The look at the gateway's session time, then three of the asker's.
    fake.served_after = 4

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert clock.slept == [drafts.POLL_SECONDS] * 3
    assert confirmed.answer is not None


def test_a_confirmed_draft_waits_for_its_askers_build_not_the_apps(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    older = fake.current_build_id
    assert older is not None
    fake.sessions = {TOKEN: older}
    clock = FakeClock()
    sleep = clock._sleep

    def promoted(seconds: float) -> None:
        sleep(seconds)
        fake.sessions.clear()

    clock.sleep = promoted

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert clock.slept == [drafts.POLL_SECONDS]
    assert confirmed.draft["build_id"] == fake.current_build_id != older
    assert confirmed.answer is not None
    assert confirmed.answer["semantic_query"]["build"] == fake.current_build_id


def test_a_served_build_with_another_metric_of_the_name_is_waited_out(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """The metric was removed and drafted again: the build the asker is still
    served holds the old definition, which does not complete the draft."""
    fake, view = offered
    fake.files[PATH] = drafts.render(draft(expr="SUM(stock_on_hand)"))
    older = fake.compile().id
    del fake.files[PATH]
    fake.sessions = {TOKEN: older}
    clock = FakeClock()
    sleep = clock._sleep

    def moved_on(seconds: float) -> None:
        sleep(seconds)
        fake.sessions.clear()

    clock.sleep = moved_on

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert clock.slept == [drafts.POLL_SECONDS]
    assert confirmed.answer is not None
    assert confirmed.answer["semantic_query"]["build"] == fake.current_build_id
    assert fake.current_build_id != older


def test_a_build_not_served_in_time_leaves_the_draft_pending(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    fake.served_after = 10_000

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_PENDING
    assert confirmed.draft["message"] == (
        "build 101 holds the metric, but whether its query runs is not known: no "
        "build the gateway served held it within 90 s; confirm again to check it"
    )
    assert confirmed.answer is None
    assert PATH in fake.files

    # The next confirmation, once the build is served, checks it.
    fake.served_after = 0
    again = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)
    assert again.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert again.answer is not None and "error" not in again.answer


def test_the_wait_for_the_served_build_is_the_gateways_session_and_a_margin(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    fake.served_after = 10_000
    fake.session_seconds = 200
    clock = FakeClock()

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert sum(clock.slept) == 230
    assert "held it within 230 s" in confirmed.draft["message"]


def test_a_build_compiled_after_the_drafts_that_holds_the_metric_answers(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """A job publishes while the draft is confirmed: its build holds the
    drafted file too, and is the one served."""
    fake, view = offered
    compile_ = fake.compile

    def and_a_publication(wait: bool = True) -> Any:
        built = compile_(wait)
        fake.compile = compile_  # type: ignore[method-assign]
        fake.serve({"models/other.yml": "knowledge: {}\n"})
        return built

    fake.compile = and_a_publication  # type: ignore[method-assign]
    clock = FakeClock()

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert confirmed.draft["build_id"] == fake.current_build_id == 102
    assert clock.slept == []
    assert confirmed.answer is not None
    assert confirmed.answer["semantic_query"]["build"] == 102


def test_one_confirmation_at_a_time(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    with lease.held(drafts.LEASE, holder="another draft"):
        with pytest.raises(DraftBusy):
            _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert get_draft(view["id"])["state"] == s.METRIC_DRAFT_PENDING


def test_only_the_asker_confirms_and_only_the_hash_shown(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    with pytest.raises(DraftNotFound):
        _confirmer(fake).confirm(view["id"], view["hash"], "someone_else", TOKEN)
    with pytest.raises(DraftChanged):
        _confirmer(fake).confirm(view["id"], "0" * 64, ASKER, TOKEN)
    with pytest.raises(DraftNotFound):
        _confirmer(fake).confirm("no-such-draft", view["hash"], ASKER, TOKEN)


def test_a_file_of_the_name_with_another_definition_fails_the_draft(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    fake.files[PATH] = "knowledge: {}\n"

    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert confirmed.draft["state"] == s.METRIC_DRAFT_FAILED
    assert "exists with another definition" in confirmed.draft["message"]
    assert fake.files[PATH] == "knowledge: {}\n"


def test_a_confirmation_whose_token_is_refused_keeps_the_metric_and_says_why(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    """The definition is the app's to write, so it is completed; the question
    is the asker's, and is never answered as the app instead."""
    fake, view = offered
    confirmed = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)
    assert confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED
    fake.tokens = {"another"}
    fake.calls.clear()

    again = _confirmer(fake).confirm(view["id"], view["hash"], ASKER, TOKEN)

    assert again.answer == {
        "error": "the question did not run: the member token is refused"
    }
    assert {call[1] for call in fake.gateway_calls()} == {TOKEN}


#: A token the asker's next request carries, after the first one expired.
FRESH = "a-later-token-of-meb10000"


def _expiring_during_the_compile(fake: FakeSemanticProject, clock: FakeClock) -> None:
    """The compile runs past the life of :data:`TOKEN`, five minutes: the
    gateway takes only :data:`FRESH` once it ends."""
    fake.tokens = {TOKEN}

    def past_the_tokens_life() -> None:
        clock.time += 301
        fake.tokens = {FRESH}

    fake.before_compile = past_the_tokens_life


def test_a_confirmation_whose_token_expires_while_it_compiles_is_checked_again(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    clock = FakeClock()
    _expiring_during_the_compile(fake, clock)
    fake.engine = lambda statement: NO_FUNCTION

    confirmed = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )

    assert confirmed.moved
    assert confirmed.draft["state"] == s.METRIC_DRAFT_PENDING
    message = confirmed.draft["message"]
    assert message.startswith(
        "build 101 holds the metric, but whether its query runs is not known: "
    )
    assert "the member token is refused" in message
    assert message.endswith("; confirm again to check it")
    assert confirmed.answer is None
    assert fake.files[PATH] == view["definition"]

    again = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, FRESH
    )

    assert again.draft["state"] == s.METRIC_DRAFT_FAILED
    assert "serves the metric, but its query cannot run" in again.draft["message"]
    assert f"{PATH} was deleted again" in again.draft["message"]
    assert PATH not in fake.files
    # Saved by the first confirmation only, which recorded it.
    assert len([c for c in fake.calls if c[:2] == ("save_file", PATH)]) == 1


def test_a_confirmation_checked_again_with_a_live_token_answers(
    offered: tuple[FakeSemanticProject, dict[str, Any]],
) -> None:
    fake, view = offered
    clock = FakeClock()
    _expiring_during_the_compile(fake, clock)
    first = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, TOKEN
    )
    assert first.draft["state"] == s.METRIC_DRAFT_PENDING

    again = _confirmer(fake, clock=clock).confirm(
        view["id"], view["hash"], ASKER, FRESH
    )

    assert again.draft["state"] == s.METRIC_DRAFT_COMPLETED
    assert again.draft["message"] is None
    assert again.answer is not None
    assert json.loads(again.answer["sql_response_from_db"][0]) == [
        {"stock_value": 1234.5}
    ]
    assert fake.files[PATH] == view["definition"]
