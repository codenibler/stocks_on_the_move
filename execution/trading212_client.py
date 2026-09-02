from __future__ import annotations

import base64
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


class Trading212Error(RuntimeError):
    pass


def _parse_iso_datetime(value: Any) -> Optional[datetime]:
    """Parse a broker ISO-8601 timestamp into an aware UTC datetime."""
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


class Trading212Client:
    def __init__(
        self,
        *,
        api_key: str,
        api_secret: str,
        base_url: str,
        timeout_seconds: float = 30.0,
        retries: int = 3,
        retry_sleep_seconds: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.retries = max(1, retries)
        self.retry_sleep_seconds = max(0.0, retry_sleep_seconds)
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": self._build_auth_header(api_key, api_secret),
            "Accept": "application/json",
        })
        logger.info("Trading212 client configured for %s", self.base_url)

    def get_instruments(self) -> Any:
        return self._request("GET", "/api/v0/equity/metadata/instruments")

    def get_positions(self) -> Any:
        return self._request("GET", "/api/v0/equity/positions")

    def get_account_summary(self) -> Any:
        return self._request("GET", "/api/v0/equity/account/summary")

    def get_pies(self) -> Any:
        return self._request("GET", "/api/v0/equity/pies")

    def get_cash_transactions(self, *, time_from: str | None = None) -> List[dict]:
        """Fetch all paginated account cash transactions from an optional time.

        The broker rejects ``time`` unless ``cursorId`` accompanies it ("Both or
        none of cursorId and time must be provided"), and there is no cursor to
        send on the first page. The window is therefore applied client-side
        after the pages have been collected.
        """
        path = "/api/v0/equity/history/transactions"
        params: Optional[Dict[str, Any]] = {"limit": 50}
        cutoff = _parse_iso_datetime(time_from)

        transactions: List[dict] = []
        visited_paths: set[str] = set()
        while path:
            if path in visited_paths:
                raise Trading212Error(f"Repeated pagination path returned for transactions: {path}")
            visited_paths.add(path)
            response = self._request("GET", path, params=params)
            params = None
            if not isinstance(response, dict):
                raise Trading212Error("Transactions response was not an object")
            items = response.get("items")
            if not isinstance(items, list):
                raise Trading212Error("Transactions response did not contain an items list")
            transactions.extend(item for item in items if isinstance(item, dict))
            next_page_path = response.get("nextPagePath")
            path = str(next_page_path).strip() if next_page_path else ""

        if cutoff is not None:
            fetched = len(transactions)
            transactions = [
                item
                for item in transactions
                if (_parse_iso_datetime(item.get("dateTime")) or cutoff) >= cutoff
            ]
            logger.info(
                "Retrieved %s account cash transactions (%s on or after %s)",
                fetched,
                len(transactions),
                time_from,
            )
            return transactions

        logger.info("Retrieved %s account cash transactions", len(transactions))
        return transactions

    def place_market_order(
        self,
        *,
        ticker: str,
        quantity: float,
        extended_hours: bool = False,
    ) -> Any:
        payload = {
            "ticker": ticker,
            "quantity": quantity,
            "extendedHours": extended_hours,
        }
        logger.info(
            "Placing market order: ticker=%s quantity=%s extendedHours=%s",
            ticker,
            quantity,
            extended_hours,
        )
        return self._request("POST", "/api/v0/equity/orders/market", json=payload)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
    ) -> Any:
        url = path
        if not path.startswith("http"):
            url = f"{self.base_url}{path}"

        for attempt in range(1, self.retries + 1):
            try:
                response = self.session.request(
                    method,
                    url,
                    params=params,
                    json=json,
                    timeout=self.timeout_seconds,
                )
                break
            except requests.RequestException as exc:
                if attempt >= self.retries:
                    logger.error(
                        "Trading212 request failed: %s %s (%s)",
                        method,
                        url,
                        exc,
                    )
                    raise Trading212Error(str(exc)) from exc
                logger.warning(
                    "Trading212 request failed: %s %s (%s) attempt=%s/%s retrying in %.1fs",
                    method,
                    url,
                    exc,
                    attempt,
                    self.retries,
                    self.retry_sleep_seconds,
                )
                time.sleep(self.retry_sleep_seconds)
                continue

        if response.status_code >= 400:
            message = response.text.strip()
            logger.error(
                "Trading212 API error: %s %s status=%s body=%s",
                method,
                url,
                response.status_code,
                message,
            )
            raise Trading212Error(f"HTTP {response.status_code} for {url}: {message}")

        if response.content:
            try:
                return response.json()
            except ValueError as exc:
                logger.error("Trading212 response was not valid JSON: %s", exc)
                raise Trading212Error("Invalid JSON response from Trading212") from exc
        return None

    @staticmethod
    def _build_auth_header(api_key: str, api_secret: str) -> str:
        credentials = f"{api_key}:{api_secret}".encode("utf-8")
        encoded = base64.b64encode(credentials).decode("ascii")
        return f"Basic {encoded}"
