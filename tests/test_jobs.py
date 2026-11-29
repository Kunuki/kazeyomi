"""Job progress: log parsing, rates and ETA."""
from __future__ import annotations

import time

from kazeyomi import jobs


def test_progress_lines_and_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "LOG_DIR", tmp_path)
    now = time.localtime()
    h, m = now.tm_hour, now.tm_min
    (tmp_path / "fetch_mal.log").write_text(
        f"{h:02d}:{m:02d}:00 INFO     characters 100/1000 {{'x': 1}}\n"
        f"                  continuation line\n"
        f"{h:02d}:{m:02d}:50 INFO     characters 200/1000 {{'x': 2}}\n"
    )
    lines = jobs._progress_lines(jobs._log_text("fetch_mal.log"), r"characters (\d+)/(\d+)")
    assert [(d, t) for _, d, t in lines] == [(100, 1000), (200, 1000)]
    assert abs(jobs._log_rate(lines) - 2.0) < 1e-6  # 100 pages in 50 s
    assert jobs._exited("...\nexit=0\n") == 0 and jobs._exited("no exit") is None


def test_finish_computes_eta_and_done_state():
    j = jobs.Job("k", "n", "u", 250, 1000, "running", rate_per_s=5.0)
    assert jobs._finish(j).eta_s == 150.0
    d = jobs.Job("k", "n", "u", 990, 1000, "done")
    assert jobs._finish(d).done == 1000 and d.eta_s == 0.0
    assert jobs.fmt_eta(150) == "2 min" and jobs.fmt_eta(7200) == "2.0 h" and jobs.fmt_eta(3 * 86400) == "3.0 d" and jobs.fmt_eta(None) == "–"


def test_collect_runs_against_empty_db(tmp_db, tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "LOG_DIR", tmp_path)
    monkeypatch.setattr(jobs, "_running", lambda pattern: False)
    monkeypatch.setattr(jobs, "_worker", lambda cmd: False)
    out = jobs.as_dicts()
    assert [j["key"] for j in out] == ["mal", "mal_pics", "portraits", "danbooru_official", "fancaps"]
    assert all(j["status"] == "idle" for j in out)
