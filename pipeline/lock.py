"""The lock on the model code: SHA-256 of every file in pipeline/ that defines the locked models (scripts, lexicon, show list).

Locked 2026-11-28 by the reviewer: the personality model and the loli / shota design model F. The run scripts call this
first and stop when anything changed. Relocking is the reviewer's decision only.

usage: uv run python pipeline/lock.py                         check (exit 1 when a locked file changed, was added or removed)
       uv run python pipeline/lock.py --relock --reason "..."  record the current files (only on the reviewer's explicit decision)
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "LOCK.sha256"
UNLOCKED = {"lock.py", "LOCK.sha256", "README.md", "run_personality.sh", "run_loli.sh"}  # tooling and docs, not the model


def current() -> dict[str, str]:
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(HERE.iterdir())
            if f.is_file() and f.name not in UNLOCKED and f.suffix in (".py", ".json")}


def recorded() -> dict[str, str]:
    out = {}
    for line in LOCK.read_text().splitlines():
        if line and not line.startswith("#"):
            h, name = line.split(maxsplit=1)
            out[name] = h
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relock", action="store_true")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    if a.relock:
        if not a.reason.strip():
            sys.exit("--relock needs --reason (the reviewer's decision)")
        cur = current()
        LOCK.write_text(f"# locked model code, {time.strftime('%Y-%m-%d')}: {a.reason.strip()}\n" + "".join(f"{h}  {n}\n" for n, h in cur.items()))
        print(f"locked {len(cur)} files")
        return 0
    old, cur = recorded(), current()
    changed = sorted(n for n in old.keys() & cur.keys() if old[n] != cur[n])
    added, removed = sorted(cur.keys() - old.keys()), sorted(old.keys() - cur.keys())
    if changed or added or removed:
        print("LOCKED MODEL CODE CHANGED:" + "".join(f"\n  {k}: {', '.join(v)}" for k, v in (("changed", changed), ("added", added), ("removed", removed)) if v))
        print("Revert the change, or relock only on the reviewer's explicit decision (--relock --reason ...).")
        return 1
    print(f"lock ok: {len(cur)} files unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
