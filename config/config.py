from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from typing import Optional

from dotenv import load_dotenv

from config.env import env_bool

load_dotenv(override=True)


def _parse_optional_date(value: Optional[str]) -> Optional[date]:
    """Parse an ISO date, treating blank/invalid text as "no boundary"."""
    text = (value or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


@dataclass(frozen=True)
class Trading212Config:
    data_fetch_api_key: str
    data_fetch_api_secret: str
    data_fetch_base_url: str
    timeout_seconds: float
    retries: int
    retry_sleep_seconds: float


@dataclass(frozen=True)
class StrategyConfig:
    history_lookback: str
    momentum_lookback: str
    price_interval: str
    annualization_factor: float
    retries: int
    retry_sleep_seconds: float
    batch_size: int
    atr_period: int
    sma_short: int
    sma_long: int
    gap_threshold: float
    gap_lookback_days: int
    top_n: int
    chart_bucket: int
    risk_fraction: float
    sp500_ticker: str
    sp500_lookback: str
    sp400_ticker: str
    sp600_ticker: str
    performance_start_date: date | None
    rebalance_threshold: float
    max_position_fraction: float
    no_data_abort_threshold: int


@dataclass(frozen=True)
class RuntimeConfig:
    log_root: str
    run_log_root: str
    log_level: str
    holdings_pie_delay_seconds: float


@dataclass(frozen=True)
class TelegramConfig:
    enabled: bool
    api_token: str
    user_id: str
    timeout_seconds: float
    send_delay_seconds: float


def _normalize_base_url(base_url: Optional[str]) -> Optional[str]:
    if not base_url:
        return None
    base_url = base_url.strip().rstrip("/")
    if not base_url:
        return None
    if base_url.endswith("/api/v0"):
        base_url = base_url[:-7]
    return base_url


def _resolve_base_url() -> str:
    base_url = _normalize_base_url(os.getenv("TRADING212_BASE_URL"))
    if base_url:
        return base_url
    env = os.getenv("TRADING212_ENV", "demo").strip().lower()
    if env == "live":
        return "https://live.trading212.com"
    return "https://demo.trading212.com"


def get_trading212_config() -> Trading212Config:
    data_fetch_api_key = os.getenv("TRADING212_DATA_FETCH_API_KEY")
    data_fetch_api_secret = os.getenv("TRADING212_DATA_FETCH_API_SECRET")
    if (
        not data_fetch_api_key
        or not data_fetch_api_secret
    ):
        missing = [name for name, value in {
            "TRADING212_DATA_FETCH_API_KEY": data_fetch_api_key,
            "TRADING212_DATA_FETCH_API_SECRET": data_fetch_api_secret,
        }.items() if not value]
        raise ValueError(f"Missing Trading212 credentials: {', '.join(missing)}")

    timeout_seconds = float(os.getenv("TRADING212_TIMEOUT_SECONDS", "30"))
    retries = int(os.getenv("TRADING212_RETRIES", "3"))
    retry_sleep_seconds = float(os.getenv("TRADING212_RETRY_SLEEP", "1"))
    fallback_base_url = _resolve_base_url()
    data_fetch_base_url = _normalize_base_url(os.getenv("TRADING212_DATA_FETCH_BASE_URL")) or fallback_base_url
    return Trading212Config(
        data_fetch_api_key=data_fetch_api_key,
        data_fetch_api_secret=data_fetch_api_secret,
        data_fetch_base_url=data_fetch_base_url,
        timeout_seconds=timeout_seconds,
        retries=retries,
        retry_sleep_seconds=retry_sleep_seconds,
    )


def get_strategy_config() -> StrategyConfig:
    return StrategyConfig(
        history_lookback=os.getenv("HISTORY_LOOKBACK", "6mo"),
        momentum_lookback=os.getenv("MOMENTUM_LOOKBACK", "3mo"),
        price_interval=os.getenv("PRICE_INTERVAL", "1d"),
        annualization_factor=float(os.getenv("ANNUALIZATION_FACTOR", "252")),
        retries=int(os.getenv("YFINANCE_RETRIES", "3")),
        retry_sleep_seconds=float(os.getenv("YFINANCE_RETRY_SLEEP", "1")),
        batch_size=int(os.getenv("YFINANCE_BATCH_SIZE", "100")),
        atr_period=int(os.getenv("ATR_PERIOD", "20")),
        sma_short=int(os.getenv("SMA_SHORT", "100")),
        sma_long=int(os.getenv("SMA_LONG", "200")),
        gap_threshold=float(os.getenv("GAP_THRESHOLD", "0.15")),
        gap_lookback_days=int(os.getenv("GAP_LOOKBACK", "90")),
        top_n=int(os.getenv("TOP_N", "50")),
        chart_bucket=int(os.getenv("CHART_BUCKET", "25")),
        risk_fraction=float(os.getenv("RISK_FRACTION", "0.02")),
        sp500_ticker=os.getenv("SP500_TICKER", "^GSPC"),
        sp500_lookback=os.getenv("SP500_LOOKBACK", "1y"),
        sp400_ticker=os.getenv("SP400_TICKER", "^SP400"),
        sp600_ticker=os.getenv("SP600_TICKER", "^SP600"),
        performance_start_date=_parse_optional_date(
            os.getenv("PERFORMANCE_START_DATE", "2026-08-24")
        ),
        rebalance_threshold=float(os.getenv("REBALANCE_THRESHOLD", "0.01")),
        max_position_fraction=float(os.getenv("MAX_POSITION_FRACTION", "0.10")),
        no_data_abort_threshold=int(os.getenv("NO_DATA_ABORT_THRESHOLD", "250")),
    )


def get_runtime_config() -> RuntimeConfig:
    return RuntimeConfig(
        log_root=os.getenv("LOG_ROOT", "logs"),
        run_log_root=os.getenv("RUN_LOG_ROOT", "run_logs"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        holdings_pie_delay_seconds=float(os.getenv("HOLDINGS_PIE_DELAY_SECONDS", "15")),
    )


def get_telegram_config() -> TelegramConfig:
    return TelegramConfig(
        enabled=env_bool("TELEGRAM_ENABLED", default=False),
        api_token=os.getenv("TELEGRAM_API_TOKEN", ""),
        user_id=os.getenv("TELEGRAM_USER_ID", ""),
        timeout_seconds=float(os.getenv("TELEGRAM_TIMEOUT_SECONDS", "30")),
        send_delay_seconds=float(os.getenv("TELEGRAM_SEND_DELAY_SECONDS", "1.0")),
    )
