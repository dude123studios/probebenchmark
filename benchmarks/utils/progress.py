"""
Utility helpers for incremental saving and resume support in benchmarks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple

import pandas as pd


def load_existing_progress(
    path: Path,
    *,
    id_column: str = "example_id",
    source_column: Optional[str] = None,
    source_value: Optional[str] = None,
) -> Tuple[Set[int], Optional[pd.DataFrame]]:
    """
    Load an existing CSV of benchmark results and return the set of processed IDs.
    Optionally filter by a source column/value when tracking per-dataset progress.
    Returns a tuple of (processed_ids, dataframe or None if unreadable/missing).
    """
    processed: Set[int] = set()
    if not path.exists():
        return processed, None
    
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"⚠️  Could not read progress file at {path}: {exc}")
        return processed, None
    
    if id_column not in df.columns:
        print(f"⚠️  Progress file at {path} is missing '{id_column}'. Resume may reprocess.")
        return processed, df
    
    subset = df
    if source_column and source_value is not None:
        if source_column in df.columns:
            subset = df[df[source_column] == source_value]
        else:
            print(f"⚠️  Progress file at {path} missing '{source_column}'. Cannot filter by source.")
    
    for val in subset[id_column].dropna().tolist():
        try:
            processed.add(int(val))
        except (TypeError, ValueError):
            continue
    
    return processed, df


def append_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    """
    Append rows to a CSV, writing headers only when the file is created.
    Clears the provided list in-place after a successful write.
    """
    if not rows:
        return
    
    try:
        df = pd.DataFrame(rows)
        write_header = not path.exists() or path.stat().st_size == 0
        
        # Use proper CSV formatting with quoting for text fields
        df.to_csv(
            path, 
            mode="a", 
            header=write_header, 
            index=False,
            quoting=1,  # QUOTE_ALL - quote all fields
            escapechar=None,
            doublequote=True
        )
        rows.clear()
    except Exception as e:
        print(f"⚠️  Error saving to {path}: {e}")
        raise



