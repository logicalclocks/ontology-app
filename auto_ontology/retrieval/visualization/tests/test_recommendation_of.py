# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A chart spec gives back the recommendation that draws it, so a saved
chart is rebuilt from a later result with no model call."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from auto_ontology.retrieval.visualization.chart_specs import (
    build_chart_spec,
    recommendation_of,
)
from auto_ontology.retrieval.visualization.prompts import PlotRecommendation

BY_CATEGORY = pd.DataFrame(
    {
        "customer_category": ["Supermarket", "Novelty Shop", "Corporate"],
        "total_line_amount": [1284310.5, 942118.2, 611904.75],
    }
)
BY_MONTH_AND_STATUS = pd.DataFrame(
    {
        "order_date_month": ["2025-01", "2025-01", "2025-02", "2025-02"],
        "order_status": ["Delivered", "Cancelled", "Delivered", "Cancelled"],
        "order_count": [31, 4, 42, 2],
    }
)


def _plot(**fields: Any) -> PlotRecommendation:
    return PlotRecommendation(**{"plot_type": "bar", "title": "Revenue", **fields})


def _round_trip(frame: pd.DataFrame, plot: PlotRecommendation) -> PlotRecommendation:
    spec = build_chart_spec(frame, plot)
    assert spec is not None
    found = recommendation_of(spec, list(frame.columns))
    assert found is not None
    assert build_chart_spec(frame, found) == spec
    return found


@pytest.mark.parametrize("plot_type", ["bar", "hbar", "line", "area", "delta"])
def test_a_chart_of_one_series_is_drawn_again_from_its_axes(plot_type: str) -> None:
    found = _round_trip(
        BY_CATEGORY,
        _plot(
            plot_type=plot_type,
            x="customer_category",
            y="total_line_amount",
            y_format="currency",
        ),
    )

    assert (found.plot_type, found.x, found.y, found.hue, found.y_format) == (
        plot_type,
        "customer_category",
        "total_line_amount",
        None,
        "currency",
    )


def test_a_later_result_is_charted_by_the_same_columns() -> None:
    found = _round_trip(
        BY_CATEGORY, _plot(x="customer_category", y="total_line_amount")
    )
    later = pd.DataFrame(
        {
            "customer_category": ["Supermarket", "Kiosk"],
            "total_line_amount": [1300000.0, 120880.4],
        }
    )

    spec = build_chart_spec(later, found)

    assert spec is not None
    assert spec["data"] == [
        {"customer_category": "Supermarket", "total_line_amount": 1300000},
        {"customer_category": "Kiosk", "total_line_amount": 120880.4},
    ]


def test_the_column_the_series_were_split_by_is_the_one_that_is_no_axis() -> None:
    found = _round_trip(
        BY_MONTH_AND_STATUS,
        _plot(x="order_date_month", y="Order_Count", hue="order_status"),
    )

    assert (found.plot_type, found.x, found.hue) == (
        "grouped-bar",
        "order_date_month",
        "order_status",
    )
    assert found.y == "Order_Count", "the answer's own word for the value axis"


def test_one_series_of_a_split_chart_is_still_split() -> None:
    delivered = BY_MONTH_AND_STATUS[BY_MONTH_AND_STATUS["order_status"] == "Delivered"]

    found = _round_trip(
        delivered,
        _plot(
            plot_type="line",
            x="order_date_month",
            y="order_count",
            hue="order_status",
        ),
    )

    assert found.hue == "order_status"


def test_a_single_row_s_tiles_are_drawn_again_as_tiles() -> None:
    frame = pd.DataFrame({"order_count": [42]})
    spec = build_chart_spec(frame, _plot(plot_type="kpi", title="Orders in March"))

    found = recommendation_of(spec, ["order_count"])

    assert found == PlotRecommendation(plot_type="kpi", title="Orders in March")
    assert build_chart_spec(pd.DataFrame({"order_count": [57]}), found) == {
        "title": "Orders in March",
        "kpis": [{"label": "order_count", "value": "57"}],
    }


def test_a_split_that_cannot_be_told_from_the_columns_gives_no_recommendation() -> None:
    frame = BY_MONTH_AND_STATUS.assign(order_salesperson="Archer Lamble")
    spec = build_chart_spec(
        frame, _plot(x="order_date_month", y="order_count", hue="order_status")
    )

    assert recommendation_of(spec, list(frame.columns)) is None


def test_a_spec_whose_columns_the_result_no_longer_has_gives_none() -> None:
    spec = build_chart_spec(
        BY_CATEGORY, _plot(x="customer_category", y="total_line_amount")
    )

    assert (
        recommendation_of(spec, ["customer.buying_group", "total_line_amount"]) is None
    )
    assert recommendation_of(spec, ["customer_category", "revenue"]) is None


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"title": "No tiles", "kpis": []},
        {"type": "pie", "x": {"key": "a"}, "series": [{"key": "b"}]},
        {"type": "bar", "x": "a", "series": [{"key": "b"}]},
        {"type": "bar", "x": {"key": "a"}, "series": ["b"]},
        {"type": "bar", "x": {"key": "a"}, "series": []},
        {
            "type": "bar",
            "x": {"key": "a"},
            "y": {"format": "furlongs"},
            "series": [{"key": "b"}],
        },
    ],
)
def test_what_is_no_spec_of_this_module_gives_none(spec: dict[str, Any]) -> None:
    assert recommendation_of(spec, ["a", "b"]) is None
