from __future__ import annotations

import csv
import os
import sys
import tempfile
import unittest
from datetime import date
from unittest.mock import Mock

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from execution.trading212_client import Trading212Client
from reports.performance import (
    ExternalCashFlow,
    PortfolioSnapshot,
    build_equity_comparison,
    extract_external_cash_flows,
    load_portfolio_snapshots,
)


class CashFlowTest(unittest.TestCase):
    def test_deposits_and_withdrawals_are_signed_and_fees_are_excluded(self) -> None:
        transactions = [
            {
                "amount": -500,
                "currency": "EUR",
                "dateTime": "2026-05-01T10:00:00Z",
                "reference": "deposit-1",
                "type": "DEPOSIT",
            },
            {
                "amount": 125,
                "currency": "EUR",
                "dateTime": "2026-05-10T10:00:00Z",
                "reference": "withdraw-1",
                "type": "WITHDRAW",
            },
            {
                "amount": -2,
                "currency": "EUR",
                "dateTime": "2026-05-11T10:00:00Z",
                "reference": "fee-1",
                "type": "FEE",
            },
        ]

        flows = extract_external_cash_flows(transactions, account_currency="EUR")

        self.assertEqual([flow.amount for flow in flows], [500.0, -125.0])

    def test_cash_flow_is_applied_equally_to_sp500_benchmark(self) -> None:
        snapshots = [
            PortfolioSnapshot(date(2026, 1, 2), 100.0),
            PortfolioSnapshot(date(2026, 1, 5), 120.0),
            PortfolioSnapshot(date(2026, 1, 6), 109.0),
        ]
        flows = [
            ExternalCashFlow(date(2026, 1, 5), 10.0, "DEPOSIT"),
            ExternalCashFlow(date(2026, 1, 6), -12.0, "WITHDRAW"),
        ]
        prices = pd.Series(
            [100.0, 110.0, 111.0],
            index=pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"]),
        )

        points = build_equity_comparison(snapshots, flows, prices)

        self.assertAlmostEqual(points[0].benchmark_equity, 100.0)
        self.assertAlmostEqual(points[1].benchmark_equity, 120.0)
        expected_units = (1.0 + (10.0 / 110.0)) - (12.0 / 111.0)
        self.assertAlmostEqual(points[2].benchmark_equity, expected_units * 111.0)
        self.assertEqual(points[1].external_cash_flow, 10.0)
        self.assertEqual(points[2].external_cash_flow, -12.0)


class SnapshotTest(unittest.TestCase):
    def test_loads_total_equity_from_dated_run_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = os.path.join(tmpdir, "2026-01-02")
            os.makedirs(run_dir)
            with open(os.path.join(run_dir, "portfolio_state.csv"), "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["row_type", "total_portfolio_value"])
                writer.writerow(["TOTAL", "1234.56"])

            snapshots = load_portfolio_snapshots(tmpdir)

        self.assertEqual(snapshots, [PortfolioSnapshot(date(2026, 1, 2), 1234.56)])

    def test_start_date_drops_earlier_run_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for directory_name, equity in (("2026-01-02", "100"), ("2026-08-24", "200")):
                run_dir = os.path.join(tmpdir, directory_name)
                os.makedirs(run_dir)
                with open(os.path.join(run_dir, "portfolio_state.csv"), "w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["row_type", "total_portfolio_value"])
                    writer.writerow(["TOTAL", equity])

            snapshots = load_portfolio_snapshots(tmpdir, start_date=date(2026, 8, 24))

        self.assertEqual(snapshots, [PortfolioSnapshot(date(2026, 8, 24), 200.0)])


class TransactionPaginationTest(unittest.TestCase):
    def test_client_follows_next_page_path(self) -> None:
        client = object.__new__(Trading212Client)
        client._request = Mock(
            side_effect=[
                {
                    "items": [{"reference": "one", "dateTime": "2026-01-02T10:00:00Z"}],
                    "nextPagePath": "/api/v0/equity/history/transactions?cursor=next",
                },
                {
                    "items": [{"reference": "two", "dateTime": "2026-01-03T10:00:00Z"}],
                    "nextPagePath": None,
                },
            ]
        )

        transactions = client.get_cash_transactions()

        self.assertEqual([item["reference"] for item in transactions], ["one", "two"])
        self.assertEqual(client._request.call_count, 2)
        first_call = client._request.call_args_list[0]
        self.assertEqual(first_call.kwargs["params"]["limit"], 50)
        self.assertIsNone(client._request.call_args_list[1].kwargs["params"])

    def test_time_window_is_applied_client_side_not_as_a_query_param(self) -> None:
        """The broker rejects ``time`` unless ``cursorId`` accompanies it."""
        client = object.__new__(Trading212Client)
        client._request = Mock(
            return_value={
                "items": [
                    {"reference": "old", "dateTime": "2025-12-31T10:00:00Z"},
                    {"reference": "new", "dateTime": "2026-01-02T10:00:00Z"},
                ],
                "nextPagePath": None,
            }
        )

        transactions = client.get_cash_transactions(time_from="2026-01-01T00:00:00Z")

        self.assertEqual([item["reference"] for item in transactions], ["new"])
        self.assertNotIn("time", client._request.call_args.kwargs["params"])


if __name__ == "__main__":
    unittest.main()
