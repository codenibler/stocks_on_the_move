from __future__ import annotations

import logging
import os
import re
import time
import csv
from datetime import date
from io import StringIO
from typing import Any, Dict, Iterable, List, Optional, Set

import pandas as pd
import requests
from dotenv import dotenv_values, load_dotenv

from execution.trading212_client import Trading212Client, Trading212Error

logger = logging.getLogger(__name__)

load_dotenv(dotenv_path=".env", override=True)

_CONSTITUENT_SUFFIX = "_CONSTITUENTS"
_SYMBOL_CLEAN_RE = re.compile(r"\s*\[[^\]]+\]\s*")
_SYMBOL_COLUMNS = {"symbol", "ticker", "ticker symbol"}
_WIKIPEDIA_USER_AGENT = os.getenv(
    "WIKIPEDIA_USER_AGENT",
    "sotm-constituents/0.1 (+https://example.com)",
)
DEFAULT_CONSTITUENT_LINKS = [
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
]


def load_constituent_links(env_path: str = ".env") -> List[str]:
    values = dotenv_values(env_path)
    links = _extract_links(values)
    if not links:
        links = _extract_links(os.environ)
    if not links:
        logger.info("No constituent links configured; using default S&P 500 URL.")
        links = list(DEFAULT_CONSTITUENT_LINKS)
    return _filter_sp500_links(links)


def _filter_sp500_links(links: Iterable[str]) -> List[str]:
    """The traded universe is the S&P 500 only.

    Any *_CONSTITUENTS entry left over in .env or the process environment that
    points at another index (S&P 400 / S&P 600) is dropped here so a stale
    variable can never quietly widen the universe back to the S&P 1500.
    """
    kept: List[str] = []
    for link in links:
        if _infer_index_label(link) == "SP500":
            kept.append(link)
        else:
            logger.warning(
                "Ignoring non-S&P 500 constituent link (universe is S&P 500 only): %s",
                link,
            )
    if not kept:
        logger.warning("No S&P 500 constituent link configured; using the default S&P 500 URL.")
        kept = list(DEFAULT_CONSTITUENT_LINKS)
    return kept


def scrape_wikipedia_constituents(
    urls: Iterable[str],
    *,
    timeout_seconds: float = 30.0,
) -> Set[str]:
    symbols, _ = scrape_wikipedia_constituents_with_sources(
        urls,
        timeout_seconds=timeout_seconds,
    )
    return symbols


def scrape_wikipedia_constituents_with_sources(
    urls: Iterable[str],
    *,
    timeout_seconds: float = 30.0,
) -> tuple[Set[str], Dict[str, Set[str]]]:
    symbols: Set[str] = set()
    index_membership: Dict[str, Set[str]] = {}
    for url in urls:
        logger.info("Fetching constituents from %s", url)
        html = _fetch_url(url, timeout_seconds=timeout_seconds)
        extracted = _extract_symbols_from_html(html, source_url=url)
        index_label = _infer_index_label(url)
        logger.info("Extracted %s symbols from %s", len(extracted), url)
        symbols.update(extracted)
        for symbol in extracted:
            key = normalize_symbol(symbol)
            if not key:
                continue
            index_membership.setdefault(key, set()).add(index_label)

    logger.info("Total unique symbols collected: %s", len(symbols))
    return symbols, index_membership


def fetch_trading212_instruments(client: Trading212Client) -> List[Dict[str, Any]]:
    instruments = client.get_instruments()
    if not isinstance(instruments, list):
        raise Trading212Error("Trading212 instruments response was not a list.")
    return instruments


def filter_tradable_instruments(instruments: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    total = 0
    missing_ticker = 0
    non_stock = 0
    non_usd = 0
    missing_currency = 0
    for inst in instruments:
        total += 1
        ticker = inst.get("ticker")
        inst_type = inst.get("type")
        currency = inst.get("currencyCode")
        if not ticker or not isinstance(ticker, str):
            missing_ticker += 1
            continue
        if inst_type != "STOCK":
            non_stock += 1
            continue
        if currency is None:
            missing_currency += 1
            continue
        if currency != "USD":
            non_usd += 1
            continue
        filtered.append(inst)
    logger.info(
        "Filtered tradable instruments: %s/%s (missing_ticker=%s, non_stock=%s, missing_currency=%s, non_usd=%s)",
        len(filtered),
        total,
        missing_ticker,
        non_stock,
        missing_currency,
        non_usd,
    )
    return filtered


def cross_reference_constituents(
    wiki_symbols: Iterable[str],
    instruments: Iterable[Dict[str, Any]],
    *,
    return_stats: bool = False,
) -> Any:
    instruments = list(instruments)
    normalized = {normalize_symbol(sym) for sym in wiki_symbols if sym}
    matched: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    base_to_instrument: Dict[str, Dict[str, Any]] = {}
    raw_base_to_instrument: Dict[str, Dict[str, Any]] = {}
    short_to_instrument: Dict[str, Dict[str, Any]] = {}

    logger.info(
        "Cross-referencing %s wiki symbols against %s instruments",
        len(normalized),
        len(instruments),
    )

    for inst in instruments:
        ticker = inst.get("ticker", "")
        base_symbol = extract_trading212_base_symbol(ticker)
        if not base_symbol:
            continue
        key = normalize_symbol(base_symbol)
        base_to_instrument.setdefault(key, inst)
        raw_base_to_instrument.setdefault(base_symbol.upper(), inst)
        short_name = inst.get("shortName")
        if short_name:
            short_to_instrument.setdefault(normalize_symbol(str(short_name)), inst)

    base_matched = 0
    for key in sorted(normalized):
        inst = base_to_instrument.get(key)
        if inst and key not in seen:
            matched.append(inst)
            seen.add(key)
            base_matched += 1

    variant_matched = 0
    for key in sorted(normalized - seen):
        for variant in _dot_variants(key):
            inst = raw_base_to_instrument.get(variant)
            if inst:
                matched.append(inst)
                seen.add(key)
                variant_matched += 1
                break

    short_matched = 0
    for key in sorted(normalized - seen):
        inst = short_to_instrument.get(key)
        if inst:
            matched.append(inst)
            seen.add(key)
            short_matched += 1

    logger.info("Matched %s symbols via normalized base tickers.", base_matched)
    logger.info("Matched %s symbols via dot/slash variants.", variant_matched)
    logger.info("Matched %s symbols via shortName metadata.", short_matched)
    logger.info("Matched %s Trading212 instruments to S&P constituents.", len(matched))
    stats = {
        "base_matched": base_matched,
        "variant_matched": variant_matched,
        "short_matched": short_matched,
        "total_matched": len(matched),
    }
    if return_stats:
        return matched, stats
    return matched


def save_universe_snapshot(
    wiki_symbols: Iterable[str],
    tradable_instruments: Iterable[Dict[str, Any]],
    matched_instruments: Iterable[Dict[str, Any]],
    *,
    output_root: str = "stock_universe",
    snapshot_date: Optional[date] = None,
    use_date_subdir: bool = True,
    index_membership: Optional[Dict[str, Iterable[str]]] = None,
) -> Dict[str, str]:
    snapshot = snapshot_date or date.today()
    output_dir = output_root
    if use_date_subdir:
        output_dir = os.path.join(output_root, snapshot.isoformat())
    os.makedirs(output_dir, exist_ok=True)

    wiki_rows = sorted({normalize_symbol(sym) for sym in wiki_symbols if sym})
    wiki_path = os.path.join(output_dir, "wiki_symbols.csv")
    _write_csv(wiki_path, ["symbol"], [[symbol] for symbol in wiki_rows])

    trading_rows = []
    for inst in tradable_instruments:
        ticker = inst.get("ticker", "")
        trading_rows.append(
            [
                ticker,
                normalize_symbol(extract_trading212_base_symbol(ticker)),
                inst.get("name", ""),
                inst.get("currencyCode", ""),
                inst.get("type", ""),
                inst.get("shortName", ""),
            ]
        )

    trading_path = os.path.join(output_dir, "212instruments.csv")
    _write_csv(
        trading_path,
        ["ticker", "base_symbol", "name", "currency", "type", "short_name"],
        trading_rows,
    )

    matched_rows = []
    for inst in matched_instruments:
        ticker = inst.get("ticker", "")
        base_symbol = normalize_symbol(extract_trading212_base_symbol(ticker))
        short_name = inst.get("shortName", "")
        indexes: List[str] = []
        if index_membership:
            indexes = list(index_membership.get(base_symbol, []))
            if short_name:
                indexes.extend(index_membership.get(normalize_symbol(str(short_name)), []))
        indexes_value = "|".join(sorted(set(indexes)))
        matched_rows.append(
            [
                ticker,
                base_symbol,
                inst.get("name", ""),
                inst.get("currencyCode", ""),
                inst.get("type", ""),
                short_name,
                indexes_value,
            ]
        )

    matched_path = os.path.join(output_dir, "matched.csv")
    _write_csv(
        matched_path,
        ["ticker", "base_symbol", "name", "currency", "type", "short_name", "indexes"],
        matched_rows,
    )

    unmatched = compute_unmatched_symbols(wiki_symbols, matched_instruments)

    unmatched_path = os.path.join(output_dir, "unmatched_stocks.csv")
    _write_csv(unmatched_path, ["symbol"], [[symbol] for symbol in unmatched])

    return {
        "wiki_symbols": wiki_path,
        "trading212_symbols": trading_path,
        "matched": matched_path,
        "unmatched": unmatched_path,
    }


def compute_unmatched_symbols(
    wiki_symbols: Iterable[str],
    matched_instruments: Iterable[Dict[str, Any]],
) -> List[str]:
    matched_symbols = {
        normalize_symbol(extract_trading212_base_symbol(i.get("ticker", "")))
        for i in matched_instruments
    }
    matched_symbols.update(
        {
            normalize_symbol(str(i.get("shortName")))
            for i in matched_instruments
            if i.get("shortName")
        }
    )
    wiki_norm = {normalize_symbol(sym) for sym in wiki_symbols}
    return sorted(sym for sym in wiki_norm if sym and sym not in matched_symbols)


def save_unmatched_symbols(
    wiki_symbols: Iterable[str],
    matched_instruments: Iterable[Dict[str, Any]],
    *,
    output_dir: str,
    filename: str = "unmatched_stocks.csv",
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    unmatched = compute_unmatched_symbols(wiki_symbols, matched_instruments)

    output_path = os.path.join(output_dir, filename)
    _write_csv(output_path, ["symbol"], [[symbol] for symbol in unmatched])
    logger.info("Saved unmatched symbols: %s", output_path)
    return output_path


def extract_trading212_base_symbol(ticker: str) -> str:
    if not ticker:
        return ""
    parts = ticker.split("_")
    if len(parts) >= 3:
        return "_".join(parts[:-2])
    return ticker


def normalize_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    cleaned = cleaned.replace(".", "_").replace("-", "_").replace("/", "_").replace(" ", "")
    return cleaned


def _extract_links(mapping: Dict[str, Any]) -> List[str]:
    links: List[str] = []
    for key in sorted(mapping.keys()):
        if not key.endswith(_CONSTITUENT_SUFFIX):
            continue
        value = mapping.get(key)
        if not value:
            continue
        links.append(str(value).strip())
    return links


def _infer_index_label(url: str) -> str:
    lower = url.lower()
    if "s%26p_500" in lower or "s&p_500" in lower:
        return "SP500"
    if "s%26p_400" in lower or "s&p_400" in lower:
        return "SP400"
    if "s%26p_600" in lower or "s&p_600" in lower:
        return "SP600"
    return "UNIDENTIFIED"


def _fetch_url(url: str, *, timeout_seconds: float, max_retries: int = 2) -> str:
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(
                url,
                timeout=timeout_seconds,
                headers={"User-Agent": _WIKIPEDIA_USER_AGENT},
            )
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            logger.warning("Failed to fetch %s (%s)", url, exc)
            if attempt >= max_retries:
                raise
            time.sleep(1)
    raise RuntimeError(f"Failed to fetch {url} after retries.")


def _extract_symbols_from_html(html: str, *, source_url: str) -> Set[str]:
    try:
        tables = pd.read_html(StringIO(html))
    except ValueError:
        logger.warning("No tables found in %s", source_url)
        return set()

    symbols: Set[str] = set()
    for df in tables:
        df = _normalize_columns(df)
        symbol_col = _find_symbol_column(df)
        if not symbol_col:
            continue
        symbols.update(_clean_symbol_series(df[symbol_col]))

    if not symbols:
        logger.warning("No symbol columns found in %s", source_url)
    return symbols


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    columns: List[str] = []
    for col in df.columns:
        if isinstance(col, tuple):
            parts = [str(part) for part in col if part and str(part) != "nan"]
            col = " ".join(parts)
        columns.append(str(col).strip())
    df.columns = columns
    return df


def _find_symbol_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        normalized = str(col).strip().lower()
        if normalized in _SYMBOL_COLUMNS:
            return col
    return None


def _clean_symbol_series(series: pd.Series) -> Set[str]:
    cleaned: Set[str] = set()
    for raw in series:
        if pd.isna(raw):
            continue
        symbol = _SYMBOL_CLEAN_RE.sub("", str(raw))
        symbol = symbol.strip().upper()
        if not symbol or symbol == "NAN":
            continue
        cleaned.add(symbol)
    return cleaned


def _dot_variants(symbol: str) -> List[str]:
    if not symbol:
        return []
    if "_" not in symbol and "-" not in symbol:
        return []
    variants: Set[str] = set()
    variants.add(symbol.replace("_", "."))
    variants.add(symbol.replace("-", "."))
    variants.add(symbol.replace("_", "/"))
    variants.add(symbol.replace("-", "/"))
    return sorted(variants)


def _write_csv(path: str, header: List[str], rows: List[List[Any]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
