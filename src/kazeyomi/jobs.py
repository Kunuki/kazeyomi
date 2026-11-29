"""Progress of the long-running fetch jobs: done / total / rate / time remaining.

One function, `collect()`, is the source of truth for both `al jobs` (terminal bars) and the browser's jobs strip.
Counts come from the database where a job records progress there (image_fetch, fancaps_image) and from the job's
log otherwise (MAL character pages). Rates come from timestamps in the database over a recent window, or from the
last two progress lines of the log. A job is `running` when its process exists, `stalled` when running but silent,
`queued` when a chained job is waiting, `done` when the log ends with its exit line.
"""
from __future__ import annotations

import re
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from . import config, db

LOG_DIR = config.DATA_DIR / "logs"
RATE_WINDOW = 900  # seconds of recent history used for database-timestamped rates
STALL_AFTER = 1200


@dataclass
class Job:
    key: str
    name: str
    unit: str
    done: int
    total: int
    status: str  # running | queued | done | stalled | idle | failed
    rate_per_s: float | None = None
    eta_s: float | None = None
    detail: str = ""
    log: str = ""

    @property
    def fraction(self) -> float:
        return min(1.0, self.done / self.total) if self.total else 0.0


# ----------------------------------------------------------------------------- helpers


def _has_table(name: str) -> bool:
    return db.scalar("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (name,)) == 1


def _running(pattern: str) -> bool:
    try:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.strip())


def _worker(cmd: str) -> bool:
    """The job's own process: `uv run al fetch <cmd>` or `<python> .../bin/al fetch <cmd>` at the start of argv,
    so shells whose script merely mentions the command (a chained starter, an editor) never count."""
    return _running(rf"^(\S*uv run al|\S*python\S* \S*/bin/al) fetch {cmd}")


def _log_text(name: str, tail_bytes: int = 200_000) -> str:
    p = LOG_DIR / name
    if not p.exists():
        return ""
    with p.open("rb") as f:
        f.seek(max(0, p.stat().st_size - tail_bytes))
        return f.read().decode("utf-8", "replace")


def _log_age(name: str) -> float | None:
    p = LOG_DIR / name
    return (time.time() - p.stat().st_mtime) if p.exists() else None


def _exited(text: str) -> int | None:
    m = re.findall(r"^exit=(\d+)", text, re.M)
    return int(m[-1]) if m else None


_TS = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\s", re.M)


def _progress_lines(text: str, pattern: str) -> list[tuple[float, int, int]]:
    """(timestamp_seconds, done, total) for every log line matching `pattern` with groups (done, total)."""
    out = []
    now = datetime.now()
    prev = None
    for line in text.splitlines():
        m = re.search(pattern, line)
        t = _TS.match(line)
        if not (m and t):
            continue
        ts = now.replace(hour=int(t.group(1)), minute=int(t.group(2)), second=int(t.group(3)), microsecond=0)
        if prev is not None and ts < prev - timedelta(hours=1):  # crossed midnight
            ts += timedelta(days=1)
        if ts > now + timedelta(minutes=5):  # a line from yesterday
            ts -= timedelta(days=1)
        prev = ts
        out.append((ts.timestamp(), int(m.group(1)), int(m.group(2))))
    return out


def _log_rate(lines: list[tuple[float, int, int]], window: int = 3) -> float | None:
    if len(lines) < 2:
        return None
    a, b = lines[-min(window, len(lines))], lines[-1]
    dt, dn = b[0] - a[0], b[1] - a[1]
    return dn / dt if dt > 0 and dn > 0 else None


def _db_rate(source: str) -> float | None:
    if not _has_table("image_fetch"):
        return None
    n = db.scalar("SELECT COUNT(*) FROM image_fetch WHERE source=? AND fetched_at > ?", (source, time.time() - RATE_WINDOW))
    first = db.scalar("SELECT MIN(fetched_at) FROM image_fetch WHERE source=? AND fetched_at > ?", (source, time.time() - RATE_WINDOW))
    if not n or not first:
        return None
    span = max(60.0, time.time() - first)
    return n / span


def _status(running: bool, log: str, text: str, queued: bool = False, last_activity: float | None = None) -> str:
    code = _exited(text)
    if code is not None and not running:
        return "done" if code == 0 else "failed"
    if running:
        age = _log_age(log)
        if last_activity:
            age = min(age or 1e9, time.time() - last_activity)
        return "stalled" if age is not None and age > STALL_AFTER else "running"
    return "queued" if queued else "idle"


def _last_fetch(source: str) -> float | None:
    return db.scalar("SELECT MAX(fetched_at) FROM image_fetch WHERE source=?", (source,)) if _has_table("image_fetch") else None


def _finish(job: Job) -> Job:
    if job.status == "done":
        job.done = max(job.done, job.total)
        job.eta_s = 0.0
    elif job.rate_per_s and job.total > job.done:
        job.eta_s = (job.total - job.done) / job.rate_per_s
    return job


# ----------------------------------------------------------------------------- jobs


def mal_characters() -> Job:
    log = "fetch_mal.log"
    text = _log_text(log)
    lines = _progress_lines(text, r"characters (\d+)/(\d+)")
    done, total = (lines[-1][1], lines[-1][2]) if lines else (0, 0)
    job = Job("mal", "MAL character pages", "pages", done, total, _status(_worker("mal$"), log, text), _log_rate(lines), log=log)
    return _finish(job)


def mal_pictures() -> Job:
    log = "fetch_mal_pictures.log"
    text = _log_text(log)
    total = db.scalar("SELECT COUNT(*) FROM character_source WHERE source='mal'")
    done = db.scalar("SELECT COUNT(*) FROM image_fetch WHERE source='mal_pics'") if _has_table("image_fetch") else 0
    running = _worker("mal-pictures")
    waiting = not running and _running("al fetch mal-pictures")  # the chained shell that starts it after `fetch mal`
    status = _status(running, log, text, queued=waiting, last_activity=_last_fetch("mal_pics"))
    job = Job("mal_pics", "MAL picture galleries", "characters", done, total, status, _db_rate("mal_pics"), log=log)
    if status == "queued":
        job.detail = "starts when MAL character pages finish"
    return _finish(job)


def portraits() -> Job:
    log = "fetch_portraits.log"
    text = _log_text(log)
    total = db.scalar("SELECT COUNT(*) FROM character WHERE image_url IS NOT NULL AND image_url NOT LIKE '%default%'")
    done = db.scalar("SELECT COUNT(*) FROM image_fetch WHERE source='portrait'") if _has_table("image_fetch") else 0
    return _finish(Job("portraits", "Portraits (AniList / MAL)", "characters", done, total, _status(_worker("portraits"), log, text, last_activity=_last_fetch("portrait")), _db_rate("portrait"), log=log))


def danbooru_official() -> Job:
    """Progress weighted by Danbooru post_count: the top of the ranking has most of the official art."""
    log = "fetch_danbooru_official.log"
    text = _log_text(log)
    if not _has_table("danbooru_tag") or not _has_table("image_fetch"):
        return Job("danbooru_official", "Danbooru official art", "characters", 0, 0, "idle")
    row = db.one(
        "SELECT COUNT(*) n, SUM(COALESCE(post_count,0)) posts, "
        "SUM(CASE WHEN f.character_id IS NOT NULL THEN 1 ELSE 0 END) n_done, "
        "SUM(CASE WHEN f.character_id IS NOT NULL THEN COALESCE(post_count,0) ELSE 0 END) posts_done, "
        "SUM(COALESCE(f.n_found,0)) found "
        "FROM danbooru_tag d LEFT JOIN image_fetch f ON f.character_id=d.character_id AND f.source='danbooru_official' "
        "WHERE d.status='found' AND d.tag IS NOT NULL"
    )
    n, posts, n_done, posts_done, found = row["n"], row["posts"] or 0, row["n_done"] or 0, row["posts_done"] or 0, row["found"] or 0
    job = Job("danbooru_official", "Danbooru official art", "characters", n_done, n, _status(_worker("danbooru-official"), log, text, last_activity=_last_fetch("danbooru_official")), log=log)
    # rate in posts-weight per second: posts of characters finished in the window / window
    recent = db.one(
        "SELECT SUM(COALESCE(d.post_count,0)) p, MIN(f.fetched_at) t0, COUNT(*) c FROM image_fetch f JOIN danbooru_tag d USING(character_id) "
        "WHERE f.source='danbooru_official' AND f.fetched_at > ?",
        (time.time() - RATE_WINDOW,),
    )
    if recent and recent["c"] and posts:
        span = max(60.0, time.time() - recent["t0"])
        posts_per_s = (recent["p"] or 0) / span
        if posts_per_s > 0:
            job.eta_s = (posts - posts_done) / posts_per_s
            job.rate_per_s = recent["c"] / span
    frac = posts_done / posts if posts else 0
    job.detail = f"{found:,} images so far; {frac:.0%} of post weight done"
    if job.status == "done":
        job.done, job.eta_s = job.total, 0.0
    return job


def fancaps() -> Job:
    log = "fetch_fancaps_images.log"
    text = _log_text(log)
    if not _has_table("fancaps_image"):
        return Job("fancaps", "fancaps screenshots", "frames", 0, 0, "idle")
    row = db.one("SELECT COUNT(*) n, SUM(status='done') d, SUM(status IN ('failed','missing')) f FROM fancaps_image")
    total, done, failed = row["n"], row["d"] or 0, row["f"] or 0
    rate = None
    m = re.findall(r"\(\s*([\d.]+)\s+img/s", text)
    if m:
        rate = float(m[-1])
    lines = _progress_lines(text, r"fancaps (\d+)/(\d+)")
    rate = _log_rate(lines) or rate
    job = Job("fancaps", "fancaps screenshots", "frames", done, total, _status(_worker("fancaps-images"), log, text), rate, log=log)
    gb = db.scalar("SELECT SUM(file_size) FROM fancaps_image WHERE status='done'") or 0
    job.detail = f"{gb/1e9:.1f} GB on disk" + (f", {failed} failed" if failed else "")
    return _finish(job)


def collect() -> list[Job]:
    return [mal_characters(), mal_pictures(), portraits(), danbooru_official(), fancaps()]


def as_dicts() -> list[dict]:
    out = []
    for j in collect():
        d = asdict(j)
        d["fraction"] = j.fraction
        out.append(d)
    return out


def fmt_eta(s: float | None) -> str:
    if s is None:
        return "–"
    if s < 60:
        return "<1 min"
    if s < 3600:
        return f"{s/60:.0f} min"
    if s < 48 * 3600:
        return f"{s/3600:.1f} h"
    return f"{s/86400:.1f} d"


def watch(interval: float = 10.0, once: bool = False) -> None:
    from rich.live import Live
    from rich.progress import BarColumn, Progress, TextColumn
    from rich.table import Table

    def render() -> Table:
        jobs = collect()
        prog = Progress(
            TextColumn("{task.fields[status]}"), TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=28), TextColumn("{task.percentage:>5.1f}%"),
            TextColumn("{task.fields[counts]}"), TextColumn("{task.fields[rate]}"), TextColumn("[cyan]{task.fields[eta]}"),
            TextColumn("[dim]{task.fields[detail]}"),
            expand=False,
        )
        colour = {"running": "[green]running", "queued": "[yellow]queued", "stalled": "[red]stalled", "done": "[blue]done", "failed": "[red]failed", "idle": "[dim]idle"}
        for j in jobs:
            rate = f"{j.rate_per_s*60:.0f}/min" if j.rate_per_s and j.rate_per_s < 2 else (f"{j.rate_per_s:.1f}/s" if j.rate_per_s else "–")
            prog.add_task(j.name, total=max(j.total, 1), completed=j.done, status=colour.get(j.status, j.status),
                          counts=f"{j.done:,}/{j.total:,} {j.unit}", rate=rate, eta=(fmt_eta(j.eta_s) + " left") if j.status in ("running", "stalled") else ("finished" if j.status == "done" else j.status), detail=j.detail)
        t = Table.grid()
        t.add_row(prog)
        t.add_row(f"[dim]{time.strftime('%H:%M:%S')}  logs in {LOG_DIR}  (Ctrl-C to stop)")
        return t

    import shutil

    from rich.console import Console

    console = Console(width=max(shutil.get_terminal_size((120, 40)).columns, 120))
    if once:
        console.print(render())
        return
    with Live(render(), console=console, refresh_per_second=1) as live:
        try:
            while True:
                time.sleep(interval)
                live.update(render())
        except KeyboardInterrupt:
            pass
