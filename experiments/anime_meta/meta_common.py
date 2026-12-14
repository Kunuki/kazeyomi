"""Shared paths and helpers of the anime-level groundwork (art style and story pillars).

Everything here is read-only on the main DB, the raw cache and the locked pipeline. Outputs go to data/experiments/anime_meta/.
"""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "pipeline"
OUT = ROOT / "data" / "experiments" / "anime_meta"
META_DB = OUT / "meta.sqlite"
SPLIT = OUT / "anime_split.parquet"
MAIN_DB = ROOT / "data" / "db" / "anime.sqlite"
RAW = ROOT / "data" / "raw"
DATASET_SPLITS = ROOT / "results" / "dataset_v1" / "splits.parquet"


def log(msg: str, *args) -> None:
    print(time.strftime("%H:%M:%S"), msg % args if args else msg, flush=True)


def main_ro() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{MAIN_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def meta_db() -> sqlite3.Connection:
    OUT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(META_DB)
    conn.row_factory = sqlite3.Row
    return conn


def pipeline_module(filename: str, name: str):
    """Import a locked pipeline file read-only (no bytecode is written: sys.dont_write_bytecode)."""
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    spec = importlib.util.spec_from_file_location(name, PIPELINE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod
