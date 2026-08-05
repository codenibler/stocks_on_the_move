from __future__ import annotations

import logging
import os
import random
import time
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import yfinance as yf
from fake_useragent import UserAgent

logger = logging.getLogger(__name__)

_USER_AGENT: Optional[UserAgent] = None
_YF_CACHE_APPLIED = False
_EURUSD_RATE: Optional[float] = None
_EURUSD_RATE_FETCHED = False
_EURUSD_RATE_ATTEMPTED = False

def _get_env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}

def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s value %r; using default %.2f", name, raw, default)
        return default


def _get_random_user_agent() -> Optional[str]:
    global _USER_AGENT
    if _USER_AGENT is None:
        try:
            _USER_AGENT = UserAgent()
        except Exception as exc:
            logger.warning("Failed to initialize fake-useragent: %s", exc)
            return None
    try:
        return _USER_AGENT.random
    except Exception as exc:
        logger.warning("Failed to generate random user agent: %s", exc)
        return None


def _apply_yfinance_user_agent() -> None:
    user_agent = _get_random_user_agent()
    if not user_agent:
        return
    try:
        from yfinance.data import YfData

        session = YfData()._session
        if session is None:
            return
        session.headers.update({"User-Agent": user_agent})
    except Exception as exc:
        logger.warning("Failed to set yfinance User-Agent: %s", exc)


def _apply_yfinance_cache_dir() -> None:
    global _YF_CACHE_APPLIED
    if _YF_CACHE_APPLIED:
        return
    cache_dir = os.getenv("YF_CACHE_DIR")
    if not cache_dir:
        return
    resolved = os.path.abspath(cache_dir)
    try:
        os.makedirs(resolved, exist_ok=True)
        from yfinance import cache as yf_cache

        yf_cache.set_cache_location(resolved)
        logger.info("Set yfinance cache location to %s", resolved)
    except Exception as exc:
        logger.warning("Failed to set yfinance cache location to %s: %s", resolved, exc)
    _YF_CACHE_APPLIED = True


def _prepare_yfinance_session() -> None:
    _apply_yfinance_cache_dir()
    _apply_yfinance_user_agent()


def get_eur_usd_rate(
    *,
    retries: int = 3,
    retry_sleep_seconds: float = 1.0,
    force: bool = False,
) -> Optional[float]:
    global _EURUSD_RATE, _EURUSD_RATE_FETCHED, _EURUSD_RATE_ATTEMPTED
    if _EURUSD_RATE_FETCHED and _EURUSD_RATE is not None:
        return _EURUSD_RATE
    if _EURUSD_RATE_ATTEMPTED and not force:
        return _EURUSD_RATE

    _EURUSD_RATE_ATTEMPTED = True
    ticker = os.getenv("EURUSD_TICKER", "EURUSD=X")
    period = os.getenv("EURUSD_LOOKBACK", "10d")
    interval = os.getenv("EURUSD_INTERVAL", "1d")

    for attempt in range(1, retries + 1):
        try:
            logger.info(
                "Fetching EUR/USD rate via yfinance: ticker=%s period=%s interval=%s attempt=%s",
                ticker,
                period,
                interval,
                attempt,
            )
            _prepare_yfinance_session()
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
                threads=_yfinance_threads_enabled(),
            )
            if df is None or df.empty:
                logger.warning("Empty EUR/USD data for %s (attempt %s)", ticker, attempt)
                continue
            df = df.dropna(how="all")
            if df.empty:
                logger.warning("All-NaN EUR/USD data for %s (attempt %s)", ticker, attempt)
                continue
            df = normalize_price_frame(df)
            series = select_price_series(df)
            if series is None or series.dropna().empty:
                logger.warning("EUR/USD data missing Close values for %s (attempt %s)", ticker, attempt)
                continue
            rate = float(series.dropna().iloc[-1])
            if rate <= 0:
                logger.warning("Invalid EUR/USD rate %.6f from %s", rate, ticker)
                continue
            _EURUSD_RATE = rate
            _EURUSD_RATE_FETCHED = True
            logger.info("Fetched EUR/USD rate %.6f from %s", rate, ticker)
            logger.info("Received EUR/USD exchange rate %.6f and stored it", rate)
            return rate
        except Exception as exc:
            logger.warning("Error fetching EUR/USD rate from %s attempt %s: %s", ticker, attempt, exc)
        time.sleep(retry_sleep_seconds)

    logger.warning("Failed to fetch EUR/USD rate from yfinance after %s attempts", retries)
    return _EURUSD_RATE


def _yfinance_threads_enabled() -> bool:
    return _get_env_bool("YFINANCE_THREADS", default=False)


def _batch_sleep_bounds() -> tuple[float, float]:
    lower = _get_env_float("YFINANCE_BATCH_SLEEP_LOWER", 1.0)
    upper = _get_env_float("YFINANCE_BATCH_SLEEP_UPPER", 5.0)
    if lower < 0:
        lower = 0.0
    if upper < lower:
        upper = lower
    return lower, upper


def _sleep_between_batches() -> None:
    lower, upper = _batch_sleep_bounds()
    if upper <= 0:
        return
    delay = random.uniform(lower, upper)
    if delay <= 0:
        return
    logger.info("Sleeping %.3f seconds before next yfinance batch", delay)
    time.sleep(delay)


def build_yfinance_tickers(base_symbol: str) -> List[str]:
    tickers = []
    symbol = base_symbol.strip().upper()
    if not symbol:
        return tickers
    tickers.append(symbol)
    stripped = symbol.strip("._-/0123456789")
    if stripped and stripped != symbol:
        tickers.append(stripped)
    if "_" in symbol:
        tickers.append(symbol.replace("_", "-"))
        tickers.append(symbol.replace("_", "."))
        tickers.append(symbol.replace("_", "/"))
    if "." in symbol:
        tickers.append(symbol.replace(".", "-"))
    if "/" in symbol:
        tickers.append(symbol.replace("/", "-"))
        tickers.append(symbol.replace("/", "."))
    return list(dict.fromkeys(tickers))


def fetch_history_with_retries(
    ticker: str,
    *,
    period: str,
    interval: str,
    retries: int,
    retry_sleep_seconds: float,
) -> Optional[pd.DataFrame]:
    for attempt in range(1, retries + 1):
        try:
            logger.debug(
                "Fetching yfinance data: ticker=%s period=%s interval=%s attempt=%s",
                ticker,
                period,
                interval,
                attempt,
            )
            _prepare_yfinance_session()
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
                threads=_yfinance_threads_enabled(),
            )
            if df is None or df.empty:
                logger.warning("Empty yfinance data for %s; skipping retries", ticker)
                return None
            else:
                df = df.dropna(how="all")
                if df.empty:
                    logger.warning("All-NaN yfinance data for %s; skipping retries", ticker)
                    return None
                else:
                    return df
        except Exception as exc:
            logger.warning("Error fetching %s on attempt %s: %s", ticker, attempt, exc)
        time.sleep(retry_sleep_seconds)
    return None


def fetch_history_range_with_retries(
    ticker: str,
    *,
    start: date,
    end: date,
    interval: str,
    retries: int,
    retry_sleep_seconds: float,
) -> Optional[pd.DataFrame]:
    """Fetch an explicit date range, including enough room for the end date."""
    download_end = end + timedelta(days=1)
    for attempt in range(1, retries + 1):
        try:
            logger.info(
                "Fetching ranged yfinance data: ticker=%s start=%s end=%s interval=%s attempt=%s",
                ticker,
                start,
                download_end,
                interval,
                attempt,
            )
            _prepare_yfinance_session()
            df = yf.download(
                ticker,
                start=start.isoformat(),
                end=download_end.isoformat(),
                interval=interval,
                progress=False,
                auto_adjust=False,
                threads=_yfinance_threads_enabled(),
            )
            if df is None or df.empty:
                logger.warning("Empty ranged yfinance data for %s on attempt %s", ticker, attempt)
            else:
                df = df.dropna(how="all")
                if not df.empty:
                    return df
        except Exception as exc:
            logger.warning("Error fetching ranged history for %s on attempt %s: %s", ticker, attempt, exc)
        if attempt < retries:
            time.sleep(retry_sleep_seconds)
    return None


def resolve_history_for_symbols(
    base_symbols: Iterable[str],
    *,
    period: str,
    interval: str,
    retries: int,
    retry_sleep_seconds: float,
    batch_size: int,
) -> Dict[str, Tuple[str, pd.DataFrame]]:
    symbols = sorted({symbol for symbol in base_symbols if symbol})
    tickers_map = {symbol: build_yfinance_tickers(symbol) for symbol in symbols}
    base_tickers = sorted(
        {variants[0] for variants in tickers_map.values() if variants}
    )

    resolved: Dict[str, Tuple[str, pd.DataFrame]] = {}
    batch_results = fetch_history_batch(
        base_tickers,
        period=period,
        interval=interval,
        retries=retries,
        retry_sleep_seconds=retry_sleep_seconds,
        batch_size=batch_size,
    )

    for base_symbol in symbols:
        variants = tickers_map.get(base_symbol, [])
        if not variants:
            continue
        base_ticker = variants[0]
        resolved_tuple = batch_results.get(base_ticker)
        if not resolved_tuple:
            continue
        resolved[base_symbol] = resolved_tuple
        logger.info("Resolved %s to yfinance ticker %s", base_symbol, resolved_tuple[0])

    unresolved_count = len([symbol for symbol in symbols if symbol not in resolved])
    if unresolved_count:
        logger.info("No yfinance data resolved for %s symbols.", unresolved_count)

    return resolved


def fetch_history_batch(
    tickers: List[str],
    *,
    period: str,
    interval: str,
    retries: int,
    retry_sleep_seconds: float,
    batch_size: int,
) -> Dict[str, Tuple[str, pd.DataFrame]]:
    results: Dict[str, Tuple[str, pd.DataFrame]] = {}
    sorted_tickers = sorted(tickers)
    chunks = list(_chunked(sorted_tickers, batch_size))
    for chunk_index, chunk in enumerate(chunks):
        batch_frames: Dict[str, pd.DataFrame] = {}
        try:
            if chunk:
                start_idx = chunk_index * batch_size + 1
                end_idx = start_idx + len(chunk) - 1
                logger.info(
                    "Fetching batch of tickers %s-%s (%s:%s)",
                    start_idx,
                    end_idx,
                    chunk[0],
                    chunk[-1],
                )
            _prepare_yfinance_session()
            batch_df = yf.download(
                chunk,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
                threads=_yfinance_threads_enabled(),
                group_by="ticker",
            )
            batch_frames = _split_batch_dataframe(batch_df, chunk)
        except Exception as exc:
            logger.warning("Batch download failed for %s tickers: %s", len(chunk), exc)

        succeeded = sum(1 for ticker in chunk if batch_frames.get(ticker) is not None and not batch_frames[ticker].empty)
        failed = len(chunk) - succeeded
        logger.info(
            "Batch result: %s succeeded, %s failed",
            succeeded,
            failed,
        )

        for ticker in chunk:
            df = batch_frames.get(ticker)
            if df is None or df.empty:
                logger.info("Retrying %s individually after batch miss", ticker)
                df = fetch_history_with_retries(
                    ticker,
                    period=period,
                    interval=interval,
                    retries=retries,
                    retry_sleep_seconds=retry_sleep_seconds,
                )
            used_ticker = ticker
            if df is None or df.empty:
                variants = build_yfinance_tickers(ticker)
                if len(variants) > 1:
                    for variant in variants[1:]:
                        logger.info("Trying variant %s for base %s", variant, ticker)
                        df = fetch_history_with_retries(
                            variant,
                            period=period,
                            interval=interval,
                            retries=retries,
                            retry_sleep_seconds=retry_sleep_seconds,
                        )
                        if df is None or df.empty:
                            continue
                        used_ticker = variant
                        break
            if df is None or df.empty:
                continue
            results[ticker] = (used_ticker, df)
        if chunk_index < len(chunks) - 1:
            _sleep_between_batches()
    return results


def normalize_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    if "Open" not in df.columns.get_level_values(0) and "Open" in df.columns.get_level_values(1):
        df = df.swaplevel(axis=1).sort_index(axis=1)
        logger.info("Swapped yfinance column levels to normalize OHLC layout.")
    normalized = pd.DataFrame(index=df.index)
    for field in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
        if field not in df.columns.get_level_values(0):
            continue
        series = _coerce_series(df.xs(field, level=0, axis=1), label=field)
        if series is not None:
            normalized[field] = series
    if normalized.empty:
        return df
    return normalized


def select_price_series(df: pd.DataFrame) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    df = normalize_price_frame(df)
    if isinstance(df.columns, pd.MultiIndex):
        for field in ("Adj Close", "Close"):
            if field in df.columns.get_level_values(0):
                return _coerce_series(df.xs(field, level=0, axis=1), label=field)
        return None
    for field in ("Adj Close", "Close"):
        if field in df.columns:
            return _coerce_series(df[field], label=field)
    return None


def _coerce_series(data: pd.DataFrame | pd.Series, *, label: str) -> Optional[pd.Series]:
    if data is None:
        return None
    if isinstance(data, pd.Series):
        return data
    if data.empty:
        return None
    if data.shape[1] == 1:
        return data.iloc[:, 0]
    logger.warning("Multiple columns for %s data; using first column.", label)
    return data.iloc[:, 0]


def _split_batch_dataframe(
    df: pd.DataFrame,
    tickers: List[str],
) -> Dict[str, pd.DataFrame]:
    if df is None or df.empty:
        return {}
    if not isinstance(df.columns, pd.MultiIndex):
        if len(tickers) == 1:
            return {tickers[0]: df}
        logger.warning("Batch download returned flat columns for multiple tickers.")
        return {}

    level0 = set(df.columns.get_level_values(0))
    level1 = set(df.columns.get_level_values(1))
    results: Dict[str, pd.DataFrame] = {}
    if any(ticker in level0 for ticker in tickers):
        for ticker in tickers:
            if ticker in level0:
                results[ticker] = df[ticker].dropna(how="all")
        return results
    if any(ticker in level1 for ticker in tickers):
        for ticker in tickers:
            if ticker in level1:
                results[ticker] = df.xs(ticker, level=1, axis=1).dropna(how="all")
        return results

    logger.warning("Batch download columns did not match requested tickers.")
    return {}


def _chunked(items: List[str], size: int) -> Iterable[List[str]]:
    if size <= 0:
        yield items
        return
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]
