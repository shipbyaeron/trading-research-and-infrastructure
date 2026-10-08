"""Load named strategy parameters from config/params.yaml.

Why this exists: every qualitative rule in docs/strategy.md becomes a named number
(core principle 3). Code must never contain magic numbers like `0.005`; it asks for
`params["risk"]["hard_stop_max_pct"]` instead. That way one file shows every assumption,
and a sensitivity test is just a different params file.
"""

from pathlib import Path
from typing import Any

import yaml

from btcmr.paths import PARAMS_FILE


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
    return params
