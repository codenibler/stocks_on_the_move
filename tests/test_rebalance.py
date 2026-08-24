import ast
import csv
import os
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.classes import AnalyzedStock, OrderRequest
from execution import portfolio
from reports.portfolio_state import save_portfolio_state_csv


def _stock(
    ticker: str,
    *,
    atr20: float,
    price: float,
    score: float = 1.0,
) -> AnalyzedStock:
    return AnalyzedStock(
        ticker=ticker,
        base_symbol=ticker.split("_")[0],
        yfinance_symbol=ticker.split("_")[0],
        name=ticker,
        score=score,
        atr20=atr20,
        current_price=price,
        sma100=price,
        max_gap_percent=None,
        slope=0.0,
        r_squared=1.0,
    )


class RebalanceOrdersTest(unittest.TestCase):
    def test_account_currency_to_usd_factor(self) -> None:
        self.assertAlmostEqual(
            portfolio.account_currency_to_usd_factor("EUR", eur_usd_rate=1.15),
            1.15,
        )
        self.assertAlmostEqual(
            portfolio.account_currency_to_usd_factor("USD", eur_usd_rate=None),
            1.0,
        )
        with self.assertRaises(ValueError):
            portfolio.account_currency_to_usd_factor("EUR", eur_usd_rate=None)
        with self.assertRaises(ValueError):
            portfolio.account_currency_to_usd_factor("GBP", eur_usd_rate=1.15)

    def test_out_of_universe_holding_is_fully_liquidated_with_explicit_reason(self) -> None:
        # MID/SMALL are legacy S&P 400 / S&P 600 holdings: absent from both the
        # ranking and the matched S&P 500 universe.
        positions = [
            {"instrument": {"ticker": "KEEP_US_EQ"}, "quantityAvailableForTrading": 4.0},
            {"instrument": {"ticker": "DROP_US_EQ"}, "quantityAvailableForTrading": 7.5},
            {"instrument": {"ticker": "MID_US_EQ"}, "quantityAvailableForTrading": 12.25},
            {"instrument": {"ticker": "SMALL_US_EQ"}, "quantityAvailableForTrading": 3.0},
        ]

        orders = portfolio.build_sell_orders(
            positions,
            keep_tickers=["KEEP_US_EQ"],
            drop_reasons={"DROP_US_EQ": "below_sma"},
            universe_tickers=["KEEP_US_EQ", "DROP_US_EQ"],
        )

        by_ticker = {order.ticker: order for order in orders}
        self.assertNotIn("KEEP_US_EQ", by_ticker)
        # entire held quantity is sold, not merely excluded from new buys
        self.assertAlmostEqual(by_ticker["MID_US_EQ"].quantity, -12.25, places=3)
        self.assertAlmostEqual(by_ticker["SMALL_US_EQ"].quantity, -3.0, places=3)
        self.assertEqual(by_ticker["MID_US_EQ"].reason, portfolio.OUT_OF_UNIVERSE_REASON)
        self.assertEqual(by_ticker["SMALL_US_EQ"].reason, portfolio.OUT_OF_UNIVERSE_REASON)
        # in-universe dropouts keep their analysis reason
        self.assertEqual(by_ticker["DROP_US_EQ"].reason, "below_sma")

    def test_build_sell_orders_without_universe_keeps_default_reason(self) -> None:
        positions = [
            {"instrument": {"ticker": "DROP_US_EQ"}, "quantityAvailableForTrading": 2.0},
        ]

        orders = portfolio.build_sell_orders(positions, keep_tickers=[])

        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].reason, portfolio.DEFAULT_DROP_REASON)
        self.assertAlmostEqual(orders[0].quantity, -2.0, places=3)

    def test_planned_sell_proceeds_use_account_currency_value(self) -> None:
        positions = [
            {
                "instrument": {"ticker": "AAA_US_EQ"},
                "quantityAvailableForTrading": 10.0,
                "currentPrice": 12.0,
                "walletImpact": {"currentValue": 100.0},
            },
            {
                "instrument": {"ticker": "BBB_US_EQ"},
                "quantityAvailableForTrading": 5.0,
                "currentPrice": 20.0,
                "walletImpact": {"currentValue": 75.0},
            },
        ]
        sell_orders = [
            OrderRequest(ticker="AAA_US_EQ", quantity=-10.0),
            OrderRequest(ticker="BBB_US_EQ", quantity=-2.0),
        ]

        proceeds = portfolio.calculate_sell_order_proceeds(
            positions,
            sell_orders=sell_orders,
        )

        self.assertAlmostEqual(proceeds, 130.0, places=2)

    def test_planned_sell_proceeds_reject_non_account_currency_value(self) -> None:
        positions = [
            {
                "instrument": {"ticker": "AAA_US_EQ"},
                "quantityAvailableForTrading": 10.0,
                "currentPrice": 12.0,
                "walletImpact": {"currentValue": 100.0, "currency": "USD"},
            }
        ]

        with self.assertRaises(ValueError):
            portfolio.calculate_sell_order_proceeds(
                positions,
                sell_orders=[OrderRequest(ticker="AAA_US_EQ", quantity=-10.0)],
                account_currency="EUR",
            )

    def test_planned_sell_proceeds_require_account_currency_value(self) -> None:
        positions = [
            {
                "instrument": {"ticker": "AAA_US_EQ"},
                "quantityAvailableForTrading": 10.0,
                "currentPrice": 12.0,
            }
        ]

        with self.assertRaises(ValueError):
            portfolio.calculate_sell_order_proceeds(
                positions,
                sell_orders=[OrderRequest(ticker="AAA_US_EQ", quantity=-10.0)],
                account_currency="EUR",
            )

    def test_rebalance_buy_and_sell(self) -> None:
        ranked = [
            _stock("A_US_EQ", atr20=2.0, price=100.0, score=3.0),
            _stock("B_US_EQ", atr20=5.0, price=10.0, score=2.0),
            _stock("C_US_EQ", atr20=1.0, price=50.0, score=1.0),
        ]
        positions = {
            "A_US_EQ": 10.05,
            "B_US_EQ": 10.0,
            "C_US_EQ": 30.0,
        }
        new_buy_orders, rebalance_buy_orders, sell_orders, remaining_cash = portfolio.build_rebalance_orders(
            ranked,
            positions_by_ticker=positions,
            cash=500.0,
            total_equity=10000.0,
            risk_fraction=0.01,
            top_n=3,
            gap_lookback_days=90,
            rebalance_threshold=0.01,
            max_position_fraction=0.10,
        )

        self.assertEqual(len(new_buy_orders), 0)
        self.assertEqual([order.ticker for order in rebalance_buy_orders], ["B_US_EQ"])
        self.assertAlmostEqual(rebalance_buy_orders[0].quantity, 10.0, places=3)

        self.assertEqual([order.ticker for order in sell_orders], ["C_US_EQ"])
        self.assertAlmostEqual(sell_orders[0].quantity, -10.0, places=3)

        self.assertAlmostEqual(remaining_cash, 900.0, places=2)

    def test_partial_buy_when_cash_is_limited(self) -> None:
        ranked = [_stock("D_US_EQ", atr20=2.0, price=20.0, score=1.0)]
        new_buy_orders, rebalance_buy_orders, sell_orders, remaining_cash = portfolio.build_rebalance_orders(
            ranked,
            positions_by_ticker={},
            cash=200.0,
            total_equity=10000.0,
            risk_fraction=0.01,
            top_n=1,
            gap_lookback_days=90,
            rebalance_threshold=0.01,
            max_position_fraction=0.10,
        )

        self.assertEqual(len(sell_orders), 0)
        self.assertEqual(len(rebalance_buy_orders), 0)
        self.assertEqual(len(new_buy_orders), 1)
        self.assertAlmostEqual(new_buy_orders[0].quantity, 10.0, places=3)
        self.assertAlmostEqual(remaining_cash, 0.0, places=2)



class HoldingsValueTest(unittest.TestCase):
    """Guards bug_008: the total-equity fallback must value *every* holding."""

    @staticmethod
    def _positions() -> list[dict]:
        return [
            # Still in the top-N.
            {
                "instrument": {"ticker": "KEEP_US_EQ"},
                "quantityAvailableForTrading": 10.0,
                "currentPrice": 20.0,
            },
            # Dropout: below SMA100 / gap-excluded / rank > top_n.
            {
                "instrument": {"ticker": "DROP_US_EQ"},
                "quantityAvailableForTrading": 5.0,
                "currentPrice": 40.0,
            },
            # Legacy out-of-universe S&P 400 holding awaiting liquidation.
            {
                "instrument": {"ticker": "MID_US_EQ"},
                "quantityAvailableForTrading": 2.0,
                "currentPrice": 100.0,
            },
        ]

    def test_holdings_value_counts_every_position_by_default(self) -> None:
        # 200 + 200 + 200: dropouts are still real equity until they are sold, so
        # the fallback total equity (cash + holdings) must not omit them.
        self.assertAlmostEqual(
            portfolio.calculate_holdings_value(self._positions()),
            600.0,
        )

    def test_holdings_value_still_filters_when_keep_tickers_given(self) -> None:
        self.assertAlmostEqual(
            portfolio.calculate_holdings_value(
                self._positions(),
                keep_tickers=["KEEP_US_EQ"],
            ),
            200.0,
        )

    def test_holdings_value_skips_unpriced_and_empty_positions(self) -> None:
        positions = [
            {
                "instrument": {"ticker": "GOOD_US_EQ"},
                "quantityAvailableForTrading": 3.0,
                "currentPrice": 10.0,
            },
            {
                "instrument": {"ticker": "NOPRICE_US_EQ"},
                "quantityAvailableForTrading": 3.0,
                "currentPrice": None,
            },
            {
                "instrument": {"ticker": "ZERO_US_EQ"},
                "quantityAvailableForTrading": 0.0,
                "currentPrice": 10.0,
            },
            {"instrument": {}, "quantityAvailableForTrading": 3.0, "currentPrice": 10.0},
        ]
        self.assertAlmostEqual(portfolio.calculate_holdings_value(positions), 30.0)


class RiskOffOrderPlanTest(unittest.TestCase):
    """Guards bug_016: a risk-off plan carries dropout sells but no ATR trims.

    ``main()`` cannot be executed here (it drives the live Trading212 and
    Telegram APIs), so the ordering invariant is asserted against the parsed
    source instead of by running it.
    """

    @staticmethod
    def _main_function() -> ast.FunctionDef:
        with open(os.path.join(PROJECT_ROOT, "main.py"), encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                return node
        raise AssertionError("main() not found in main.py")

    @staticmethod
    def _index_of_if_on_name(body: list, name: str) -> int | None:
        for index, statement in enumerate(body):
            if (
                isinstance(statement, ast.If)
                and isinstance(statement.test, ast.Name)
                and statement.test.id == name
            ):
                return index
        return None

    @staticmethod
    def _index_of_risk_off_gate(body: list) -> int | None:
        for index, statement in enumerate(body):
            test = getattr(statement, "test", None)
            if (
                isinstance(statement, ast.If)
                and isinstance(test, ast.UnaryOp)
                and isinstance(test.op, ast.Not)
                and isinstance(test.operand, ast.Name)
                and test.operand.id == "risk_on"
            ):
                return index
        return None

    def test_rebalance_sell_trims_are_planned_only_after_the_risk_off_gate(self) -> None:
        body = self._main_function().body
        risk_off_index = self._index_of_risk_off_gate(body)
        rebalance_sell_index = self._index_of_if_on_name(body, "rebalance_sell_orders")

        self.assertIsNotNone(risk_off_index, "`if not risk_on:` gate not found in main()")
        self.assertIsNotNone(
            rebalance_sell_index, "`if rebalance_sell_orders:` block not found in main()"
        )
        self.assertGreater(
            rebalance_sell_index,
            risk_off_index,
            "rebalance_sell trims must not be planned before the risk-off gate: "
            "risk-off exits only on gap >= 15%, price < SMA100 or rank outside top_n",
        )

    def test_risk_off_gate_returns_and_dropout_sells_are_planned_before_it(self) -> None:
        body = self._main_function().body
        risk_off_index = self._index_of_risk_off_gate(body)
        self.assertIsNotNone(risk_off_index)

        # Dropout (initial_sell) orders must still be planned in both regimes.
        sell_orders_index = self._index_of_if_on_name(body, "sell_orders")
        self.assertIsNotNone(sell_orders_index, "`if sell_orders:` block not found in main()")
        self.assertLess(sell_orders_index, risk_off_index)

        risk_off_branch = body[risk_off_index]
        self.assertTrue(
            any(isinstance(node, ast.Return) for node in ast.walk(risk_off_branch)),
            "the risk-off branch must return before any buy/trim planning",
        )


class PortfolioStateCsvTest(unittest.TestCase):
    def test_save_portfolio_state_csv_includes_strategy_holdings_and_totals(self) -> None:
        positions = [
            {
                "instrument": {"ticker": "AAA_US_EQ", "shortName": "AAA"},
                "quantityAvailableForTrading": 10,
                "currentPrice": 12.0,
                "quantityInPies": 0,
            },
            {
                "instrument": {"ticker": "BBB_US_EQ", "shortName": "BBB"},
                "quantityAvailableForTrading": 0,
                "quantityInPies": 5,
                "currentPrice": 30.0,
            },
            {
                "instrument": {"ticker": "CCC_US_EQ", "name": "CCC Inc"},
                "quantityAvailableForTrading": 5,
                "currentPrice": None,
                "walletImpact": {"currentValue": 55.0},
            },
            {
                "instrument": {"ticker": ""},
                "quantityAvailableForTrading": 2,
                "currentPrice": 7.0,
            },
        ]
        account_summary = {
            "cash": {
                "availableToTrade": 80.0,
                "inPies": 999.0,
                "reservedForOrders": 45.0,
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = save_portfolio_state_csv(
                log_dir=tmpdir,
                positions=positions,
                account_summary=account_summary,
            )

            self.assertTrue(os.path.isfile(output_path))
            with open(output_path, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["row_type"], "HOLDING")
        self.assertEqual(rows[0]["ticker"], "AAA_US_EQ")
        self.assertEqual(rows[0]["position_value"], "120.00")

        self.assertEqual(rows[1]["row_type"], "HOLDING")
        self.assertEqual(rows[1]["ticker"], "CCC_US_EQ")
        self.assertEqual(rows[1]["current_share_price"], "11.000000")
        self.assertEqual(rows[1]["position_value"], "55.00")

        self.assertEqual(rows[2]["row_type"], "TOTAL")
        self.assertEqual(rows[2]["holdings_total"], "175.00")
        self.assertEqual(rows[2]["available_to_trade_cash"], "80.00")
        self.assertEqual(rows[2]["total_portfolio_value"], "255.00")


if __name__ == "__main__":
    unittest.main()
