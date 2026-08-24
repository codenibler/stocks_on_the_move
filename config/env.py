"""Shared environment-variable parsing helpers.

These used to be triplicated as ``_env_bool``/``_env_float`` in ``main.py``,
``_env_bool`` in ``config/config.py`` and ``_get_env_bool``/``_get_env_float``
in ``data_fetching/market_data.py``, and had already drifted apart. Import from
here instead of adding a fourth copy.

Note: ``.env`` loading still happens exactly once, in ``config.config`` at
import time; this module deliberately only reads ``os.environ``.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "y", "on"}


def env_bool(name: str, default: bool = False) -> bool:
    """Return the boolean value of ``name``, or ``default`` when it is unset.

    Any value outside the truthy set is treated as ``False`` (unchanged from the
    previous copies of this helper).
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def env_float(name: str, default: float) -> float:
    """Return the float value of ``name``, or ``default`` when unset/unparsable.

    An unparsable value is logged as a warning and falls back to ``default``.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s value %r; using default %.2f", name, raw, default)
        return default
