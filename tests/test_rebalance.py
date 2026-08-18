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


    def test_sp600_cap_completes_crossing_position_then_stops_allocating(self) -> None:
        # Each S&P 600 name below is value-capped to 10% of equity ($1000), so the
        # 35% cap ($3500) is crossed by the fourth one, which must still be filled whole.
        ranked = [
            _stock("S1_US_EQ", atr20=1.0, price=100.0, score=6.0),
            _stock("S2_US_EQ", atr20=1.0, price=100.0, score=5.0),
            _stock("S3_US_EQ", atr20=1.0, price=100.0, score=4.0),
            _stock("S4_US_EQ", atr20=1.0, price=100.0, score=3.0),
            _stock("S5_US_EQ", atr20=1.0, price=100.0, score=2.0),
            _stock("L1_US_EQ", atr20=1.0, price=50.0, score=1.0),
        ]
        sp600 = {"S1_US_EQ", "S2_US_EQ", "S3_US_EQ", "S4_US_EQ", "S5_US_EQ"}
        new_buy_orders, rebalance_buy_orders, sell_orders, remaining_cash = portfolio.build_rebalance_orders(
            ranked,
            positions_by_ticker={},
            cash=100000.0,
            total_equity=10000.0,
            risk_fraction=0.02,
            top_n=10,
            gap_lookback_days=90,
            rebalance_threshold=0.01,
            max_position_fraction=0.10,
            sp600_tickers=sp600,
            sp600_max_fraction=0.35,
        )

        self.assertEqual(len(sell_orders), 0)
        self.assertEqual(len(rebalance_buy_orders), 0)
        quantities = {order.ticker: order.quantity for order in new_buy_orders}

        # (a) names below the cap are sized normally, (b) the crossing name is untruncated
        for ticker in ("S1_US_EQ", "S2_US_EQ", "S3_US_EQ", "S4_US_EQ"):
            self.assertIn(ticker, quantities)
            self.assertAlmostEqual(quantities[ticker], 10.0, places=3)

        # (c) S&P 600 names past the cap get no allocation at all
        self.assertNotIn("S5_US_EQ", quantities)

        # (d) non-S&P 600 names are unaffected by the cap
        self.assertAlmostEqual(quantities["L1_US_EQ"], 20.0, places=3)

        # realised S&P 600 concentration overshoots 35% because the crossing position was completed
        sp600_value = sum(
            quantities[ticker] * 100.0 for ticker in quantities if ticker in sp600
        )
        self.assertAlmostEqual(sp600_value, 4000.0, places=2)
        self.assertAlmostEqual(remaining_cash, 95000.0, places=2)

    def test_sp600_cap_does_not_force_sell_existing_holding(self) -> None:
        ranked = [
            _stock("S1_US_EQ", atr20=1.0, price=100.0, score=5.0),
            _stock("S2_US_EQ", atr20=1.0, price=100.0, score=4.0),
            _stock("S3_US_EQ", atr20=1.0, price=100.0, score=3.0),
            _stock("S4_US_EQ", atr20=1.0, price=100.0, score=2.0),
            _stock("S5_US_EQ", atr20=1.0, price=100.0, score=1.0),
        ]
        sp600 = {"S1_US_EQ", "S2_US_EQ", "S3_US_EQ", "S4_US_EQ", "S5_US_EQ"}
        new_buy_orders, rebalance_buy_orders, sell_orders, remaining_cash = portfolio.build_rebalance_orders(
            ranked,
            positions_by_ticker={"S5_US_EQ": 10.0},
            cash=100000.0,
            total_equity=10000.0,
            risk_fraction=0.02,
            top_n=10,
            gap_lookback_days=90,
            rebalance_threshold=0.01,
            max_position_fraction=0.10,
            sp600_tickers=sp600,
            sp600_max_fraction=0.35,
        )

        # (e) the capped-out holding is left exactly as it is: no sell, no buy
        self.assertEqual([order.ticker for order in sell_orders], [])
        self.assertNotIn("S5_US_EQ", {order.ticker for order in new_buy_orders})
        self.assertNotIn("S5_US_EQ", {order.ticker for order in rebalance_buy_orders})
        self.assertEqual(
            [order.ticker for order in new_buy_orders],
            ["S1_US_EQ", "S2_US_EQ", "S3_US_EQ", "S4_US_EQ"],
        )
        self.assertAlmostEqual(remaining_cash, 96000.0, places=2)


    def test_sp600_cap_still_allows_risk_driven_downsize(self) -> None:
        ranked = [
            _stock("S1_US_EQ", atr20=1.0, price=100.0, score=5.0),
            _stock("S2_US_EQ", atr20=1.0, price=100.0, score=4.0),
            _stock("S3_US_EQ", atr20=1.0, price=100.0, score=3.0),
            _stock("S4_US_EQ", atr20=1.0, price=100.0, score=2.0),
            _stock("S5_US_EQ", atr20=1.0, price=100.0, score=1.0),
        ]
        sp600 = {stock.ticker for stock in ranked}
        # S5 sits past the cap and is held well above its target of 10 qty.
        new_buy_orders, rebalance_buy_orders, sell_orders, remaining_cash = portfolio.build_rebalance_orders(
            ranked,
            positions_by_ticker={"S5_US_EQ": 20.0},
            cash=100000.0,
            total_equity=10000.0,
            risk_fraction=0.02,
            top_n=10,
            gap_lookback_days=90,
            rebalance_threshold=0.01,
            max_position_fraction=0.10,
            sp600_tickers=sp600,
            sp600_max_fraction=0.35,
        )

        # trimmed toward its target, not liquidated, and never topped up
        self.assertEqual([order.ticker for order in sell_orders], ["S5_US_EQ"])
        self.assertAlmostEqual(sell_orders[0].quantity, -10.0, places=3)
        self.assertNotIn("S5_US_EQ", {order.ticker for order in new_buy_orders})
        self.assertNotIn("S5_US_EQ", {order.ticker for order in rebalance_buy_orders})

    def test_sp600_cap_of_zero_admits_no_small_caps(self) -> None:
        ranked = [
            _stock("S1_US_EQ", atr20=1.0, price=100.0, score=2.0),
            _stock("L1_US_EQ", atr20=1.0, price=50.0, score=1.0),
        ]
        new_buy_orders, rebalance_buy_orders, sell_orders, remaining_cash = portfolio.build_rebalance_orders(
            ranked,
            positions_by_ticker={},
            cash=100000.0,
            total_equity=10000.0,
            risk_fraction=0.02,
            top_n=10,
            gap_lookback_days=90,
            rebalance_threshold=0.01,
            max_position_fraction=0.10,
            sp600_tickers={"S1_US_EQ"},
            sp600_max_fraction=0.0,
        )

        self.assertEqual(len(sell_orders), 0)
        self.assertEqual([order.ticker for order in new_buy_orders], ["L1_US_EQ"])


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
