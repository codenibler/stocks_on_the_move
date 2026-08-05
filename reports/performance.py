from __future__ import annotations

import csv
import logging
import os
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PortfolioSnapshot:
    snapshot_date: date
    equity: float


@dataclass(frozen=True)
class ExternalCashFlow:
    event_date: date
    amount: float
    transaction_type: str
    reference: str = ""


@dataclass(frozen=True)
class EquityComparisonPoint:
    snapshot_date: date
    strategy_equity: float
    benchmark_equity: float
    sp500_close: float
    external_cash_flow: float
    cumulative_external_cash_flow: float
    three_index_benchmark_equity: float | None = None
    sp400_close: float | None = None
    sp600_close: float | None = None


def load_portfolio_snapshots(log_root: str) -> list[PortfolioSnapshot]:
    """Load one strategy equity observation from each dated run directory."""
    snapshots: list[PortfolioSnapshot] = []
    if not os.path.isdir(log_root):
        return snapshots

    for directory_name in sorted(os.listdir(log_root)):
        try:
            snapshot_date = date.fromisoformat(directory_name)
        except ValueError:
            continue

        csv_path = os.path.join(log_root, directory_name, "portfolio_state.csv")
        if not os.path.isfile(csv_path):
            continue
        equity = _read_total_equity(csv_path)
        if equity is None or equity < 0:
            logger.warning("Skipping invalid portfolio equity snapshot: %s", csv_path)
            continue
        snapshots.append(PortfolioSnapshot(snapshot_date=snapshot_date, equity=equity))

    return snapshots


def _read_total_equity(csv_path: str) -> float | None:
    try:
        with open(csv_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("row_type") or "").strip().upper() != "TOTAL":
                    continue
                raw_value = row.get("total_portfolio_value")
                if raw_value in (None, ""):
                    return None
                return float(raw_value)
    except (OSError, ValueError, csv.Error) as exc:
        logger.warning("Unable to read portfolio snapshot %s: %s", csv_path, exc)
    return None


def extract_external_cash_flows(
    transactions: Iterable[dict[str, Any]],
    *,
    account_currency: str,
) -> list[ExternalCashFlow]:
    """Convert broker deposits/withdrawals into signed external cash flows.

    Deposits are positive and withdrawals are negative. Fees are deliberately
    excluded: they are strategy/account costs, not outside capital, and should
    therefore remain visible in relative performance.
    """
    normalized_currency = account_currency.strip().upper()
    cash_flows: list[ExternalCashFlow] = []
    seen: set[tuple[str, str, str, float]] = set()

    for transaction in transactions:
        if not isinstance(transaction, dict):
            continue
        transaction_type = str(transaction.get("type") or "").strip().upper()
        if transaction_type not in {"DEPOSIT", "WITHDRAW", "WITHDRAWAL", "TRANSFER"}:
            continue

        try:
            amount = float(transaction.get("amount"))
        except (TypeError, ValueError):
            logger.warning("Ignoring cash transaction with invalid amount: %s", transaction)
            continue
        if amount == 0:
            continue

        transaction_currency = str(transaction.get("currency") or "").strip().upper()
        if normalized_currency and transaction_currency and transaction_currency != normalized_currency:
            logger.warning(
                "Ignoring %s cash transaction in %s; account currency is %s",
                transaction_type,
                transaction_currency,
                normalized_currency,
            )
            continue

        event_datetime = _parse_transaction_datetime(transaction.get("dateTime"))
        if event_datetime is None:
            logger.warning("Ignoring cash transaction with invalid dateTime: %s", transaction)
            continue

        if transaction_type == "DEPOSIT":
            signed_amount = abs(amount)
        elif transaction_type in {"WITHDRAW", "WITHDRAWAL"}:
            signed_amount = -abs(amount)
        else:
            # Transfers can enter or leave the strategy account; preserve the
            # API-provided sign rather than guessing a direction.
            signed_amount = amount

        reference = str(transaction.get("reference") or "")
        identity = (
            reference,
            event_datetime.isoformat(),
            transaction_type,
            signed_amount,
        )
        if identity in seen:
            continue
        seen.add(identity)
        cash_flows.append(
            ExternalCashFlow(
                event_date=event_datetime.date(),
                amount=signed_amount,
                transaction_type=transaction_type,
                reference=reference,
            )
        )

    cash_flows.sort(key=lambda item: (item.event_date, item.reference, item.transaction_type))
    return cash_flows


def _parse_transaction_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def build_equity_comparison(
    snapshots: Sequence[PortfolioSnapshot],
    cash_flows: Sequence[ExternalCashFlow],
    sp500_prices: pd.Series,
    *,
    sp400_prices: pd.Series | None = None,
    sp600_prices: pd.Series | None = None,
) -> list[EquityComparisonPoint]:
    """Build capital-matched strategy and index benchmark observations.

    When S&P 400 and S&P 600 prices are supplied, the second benchmark is a
    buy-and-hold portfolio with one third in each index. Initial capital and
    every later external cash flow are split equally among its three sleeves.
    """
    ordered_snapshots = sorted(snapshots, key=lambda item: item.snapshot_date)
    if not ordered_snapshots:
        return []
    prices = _normalize_price_series(sp500_prices)
    if prices.empty:
        return []

    price_dates = list(prices.index)
    first_snapshot = ordered_snapshots[0]
    initial_price = _price_on_or_before(prices, price_dates, first_snapshot.snapshot_date)
    if initial_price is None or initial_price <= 0:
        raise ValueError("No valid S&P 500 close is available for the first portfolio snapshot")

    benchmark_units = first_snapshot.equity / initial_price
    blended_prices: dict[str, pd.Series] = {}
    blended_price_dates: dict[str, list[date]] = {}
    blended_units: dict[str, float] = {}
    if sp400_prices is not None and sp600_prices is not None:
        blended_prices = {
            "S&P 500": prices,
            "S&P 400": _normalize_price_series(sp400_prices),
            "S&P 600": _normalize_price_series(sp600_prices),
        }
        if any(series.empty for series in blended_prices.values()):
            raise ValueError("One or more index price histories are empty for the equal-third benchmark")
        sleeve_capital = first_snapshot.equity / 3.0
        for label, series in blended_prices.items():
            dates = list(series.index)
            blended_price_dates[label] = dates
            price = _price_on_or_before(series, dates, first_snapshot.snapshot_date)
            if price is None or price <= 0:
                raise ValueError(
                    f"No valid {label} close is available for the first portfolio snapshot"
                )
            blended_units[label] = sleeve_capital / price

    cumulative_flow = 0.0
    relevant_flows = sorted(
        (flow for flow in cash_flows if flow.event_date > first_snapshot.snapshot_date),
        key=lambda item: item.event_date,
    )
    flow_index = 0
    previous_snapshot_date = first_snapshot.snapshot_date
    points: list[EquityComparisonPoint] = []

    for snapshot_index, snapshot in enumerate(ordered_snapshots):
        period_flow = 0.0
        if snapshot_index > 0:
            while flow_index < len(relevant_flows):
                flow = relevant_flows[flow_index]
                if flow.event_date > snapshot.snapshot_date:
                    break
                if flow.event_date > previous_snapshot_date:
                    flow_price = _price_on_or_after(prices, price_dates, flow.event_date)
                    if flow_price is None or flow_price <= 0:
                        raise ValueError(
                            f"No valid S&P 500 close is available for cash flow on {flow.event_date}"
                        )
                    benchmark_units += flow.amount / flow_price
                    if blended_units:
                        sleeve_flow = flow.amount / 3.0
                        for label, units in blended_units.items():
                            series = blended_prices[label]
                            dates = blended_price_dates[label]
                            sleeve_price = _price_on_or_after(series, dates, flow.event_date)
                            if sleeve_price is None or sleeve_price <= 0:
                                raise ValueError(
                                    f"No valid {label} close is available for cash flow on {flow.event_date}"
                                )
                            blended_units[label] = units + (sleeve_flow / sleeve_price)
                    period_flow += flow.amount
                    cumulative_flow += flow.amount
                flow_index += 1

        snapshot_price = _price_on_or_before(prices, price_dates, snapshot.snapshot_date)
        if snapshot_price is None or snapshot_price <= 0:
            logger.warning("Skipping snapshot without an S&P 500 close: %s", snapshot.snapshot_date)
            previous_snapshot_date = snapshot.snapshot_date
            continue
        three_index_equity = None
        sp400_close = None
        sp600_close = None
        if blended_units:
            snapshot_prices: dict[str, float] = {}
            for label, units in blended_units.items():
                series = blended_prices[label]
                dates = blended_price_dates[label]
                price = _price_on_or_before(series, dates, snapshot.snapshot_date)
                if price is None or price <= 0:
                    raise ValueError(
                        f"No valid {label} close is available for snapshot on {snapshot.snapshot_date}"
                    )
                snapshot_prices[label] = price
            three_index_equity = sum(
                blended_units[label] * price for label, price in snapshot_prices.items()
            )
            sp400_close = snapshot_prices["S&P 400"]
            sp600_close = snapshot_prices["S&P 600"]
        points.append(
            EquityComparisonPoint(
                snapshot_date=snapshot.snapshot_date,
                strategy_equity=snapshot.equity,
                benchmark_equity=benchmark_units * snapshot_price,
                sp500_close=snapshot_price,
                external_cash_flow=period_flow,
                cumulative_external_cash_flow=cumulative_flow,
                three_index_benchmark_equity=three_index_equity,
                sp400_close=sp400_close,
                sp600_close=sp600_close,
            )
        )
        previous_snapshot_date = snapshot.snapshot_date

    return points


def _normalize_price_series(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    normalized = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    normalized = normalized[normalized > 0]
    if normalized.empty:
        return normalized
    normalized.index = pd.Index([pd.Timestamp(value).date() for value in normalized.index])
    normalized = normalized.groupby(level=0).last().sort_index()
    return normalized


def _price_on_or_before(
    prices: pd.Series,
    price_dates: Sequence[date],
    target_date: date,
) -> float | None:
    index = bisect_right(price_dates, target_date) - 1
    if index < 0:
        return None
    return float(prices.iloc[index])


def _price_on_or_after(
    prices: pd.Series,
    price_dates: Sequence[date],
    target_date: date,
) -> float | None:
    index = bisect_left(price_dates, target_date)
    if index >= len(price_dates):
        return _price_on_or_before(prices, price_dates, target_date)
    return float(prices.iloc[index])


def write_equity_comparison_csv(
    points: Sequence[EquityComparisonPoint],
    *,
    output_path: str,
) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "date",
                "strategy_equity",
                "sp500_equity",
                "sp500_close",
                "external_cash_flow_since_previous_snapshot",
                "cumulative_external_cash_flow",
                "strategy_minus_sp500",
                "sp500_sp400_sp600_equal_thirds_equity",
                "sp400_close",
                "sp600_close",
                "strategy_minus_equal_thirds_benchmark",
            ]
        )
        for point in points:
            writer.writerow(
                [
                    point.snapshot_date.isoformat(),
                    f"{point.strategy_equity:.2f}",
                    f"{point.benchmark_equity:.2f}",
                    f"{point.sp500_close:.6f}",
                    f"{point.external_cash_flow:.2f}",
                    f"{point.cumulative_external_cash_flow:.2f}",
                    f"{point.strategy_equity - point.benchmark_equity:.2f}",
                    (
                        f"{point.three_index_benchmark_equity:.2f}"
                        if point.three_index_benchmark_equity is not None
                        else ""
                    ),
                    f"{point.sp400_close:.6f}" if point.sp400_close is not None else "",
                    f"{point.sp600_close:.6f}" if point.sp600_close is not None else "",
                    (
                        f"{point.strategy_equity - point.three_index_benchmark_equity:.2f}"
                        if point.three_index_benchmark_equity is not None
                        else ""
                    ),
                ]
            )
    logger.info("Saved strategy/index benchmark equity history: %s", output_path)
    return output_path


def transaction_query_start(snapshots: Sequence[PortfolioSnapshot]) -> str | None:
    if not snapshots:
        return None
    first_date = min(snapshot.snapshot_date for snapshot in snapshots) + timedelta(days=1)
    return datetime.combine(first_date, datetime.min.time(), tzinfo=timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )
