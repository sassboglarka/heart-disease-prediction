# -*- coding: utf-8 -*-
"""

@author: sassboglarka

I/O utilities.

Intent:
- Make file loading portable (no absolute paths) by creating helper functions.
- Goal of these helper functions: Always load inputs from data/ and write outputs to outputs/.
"""

from pathlib import Path
import pandas as pd


def get_project_root() -> Path:
    """Return project root directory."""
    # When running normally, __file__ exists and we can locate the project root reliably
    try:
        # src/io_utils.py -> src/ -> project root
        return Path(__file__).resolve().parents[1]
    # when __file__ does not exist, we use the current working directory: 
    except NameError:
        return Path.cwd()


def load_csv(filename: str) -> pd.DataFrame:
    """Load a CSV located in the data/ folder."""
    # Use the formerly defined function to find the project root
    root = get_project_root()
    # Get full path to the data file
    path = root / "data" / filename
    # If the dataset is missing or mislocated: print error message
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def ensure_outputs_dir() -> Path:
    """Create outputs/ and return the path."""
    # Use the formerly defined function to find the project root
    root = get_project_root()
    # create output folder
    out = root / "outputs"
    # set exist_ok=True to make sure the program does not crash if folder already exist
    out.mkdir(parents=True, exist_ok=True)
    return out