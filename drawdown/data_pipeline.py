"""Validated, atomic market-data writes for refresh jobs."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


def validate_prices(frame: pd.DataFrame, minimum_rows: int = 1500) -> None:
    if len(frame) < minimum_rows:
        raise ValueError(f"Only {len(frame)} observations; at least {minimum_rows} are required")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("prices must use a unique datetime index")
    if frame.isna().any().any() or not all(np.issubdtype(dtype, np.number) for dtype in frame.dtypes):
        raise ValueError("prices contain missing or non-numeric values")
    if "MARKET" not in frame.columns:
        raise ValueError("prices must include a MARKET benchmark column")


def atomic_write_prices(frame: pd.DataFrame, path: str | Path) -> None:
    validate_prices(frame)
    destination = Path(path)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    frame.index.name = "date"
    frame.round(4).to_csv(temporary)
    os.replace(temporary, destination)
