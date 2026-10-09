"""Load named strategy parameters from config/params.yaml.

Why this exists: every qualitative rule in docs/strategy.md becomes a named number
(core principle 3). Code must never contain magic numbers like `0.005`; it asks for
`params["risk"]["hard_stop_max_pct"]` instead. That way one file shows every assumption,
and a sensitivity test is just a different params file.
"""

import contextlib
import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from btcmr.paths import PARAMS_FILE

# Research only: temporary overrides applied on top of the file (see `params_override`).
_OVERRIDES: list[dict[str, Any]] = []


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        out[k] = (
            _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


@contextlib.contextmanager
def params_override(changes: dict[str, Any]) -> Iterator[None]:
    """Temporarily change parameters, e.g. {"delta": {"heavy_pct": 0.05}}.

    For sensitivity tests: every load_params() call inside the block sees the change; the
    file itself is never modified, so the locked definitions stay the source of truth.
    """
    _OVERRIDES.append(changes)
    try:
        yield
    finally:
        _OVERRIDES.pop()


def load_params(path: Path | str = PARAMS_FILE) -> dict[str, Any]:
    """Read the params YAML file and return it as a nested dict.

    Args:
        path: Location of the YAML file. Defaults to config/params.yaml.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is empty or not a mapping at the top level.
    """
    path = Path(path)
    with path.open() as f:
        params = yaml.safe_load(f)
    if not isinstance(params, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    for changes in _OVERRIDES:
        params = _deep_merge(params, changes)
    return params
