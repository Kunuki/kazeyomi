"""Central configuration: paths, rate limits, user agent."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("KAZEYOMI_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "data"  # local, git-ignored: raw cache, main DB, images, pipeline working data
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "db" / "anime.sqlite"
IMAGES_DIR = DATA_DIR / "images"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
RESULTS_DIR = PROJECT_ROOT / "results"  # tracked: the locked model results
RESULTS_DB = RESULTS_DIR / "kazeyomi.sqlite"
MARKS_PATH = RESULTS_DIR / "review_marks.json"  # the reviewer's right / wrong marks (a test set, never training input)
PIPELINE_DB = DATA_DIR / "scratch" / "experiments.sqlite"  # what the pipeline publishes; `kazeyomi export` reads it

# Identify the client honestly. Set KAZEYOMI_CONTACT (e.g. an email, in your shell or .env) to add a contact to the
# User-Agent; it is never stored in the repository.
_CONTACT = os.environ.get("KAZEYOMI_CONTACT", "").strip()
USER_AGENT = os.environ.get(
    "KAZEYOMI_UA",
    "kazeyomi-research/0.1 (personal research project" + (f"; contact: {_CONTACT}" if _CONTACT else "") + ")",
)


@dataclass(frozen=True)
class HostLimit:
    """Token-bucket parameters for one host."""

    rate_per_sec: float  # sustained request rate
    burst: int = 1


# Conservative limits: AniList is in a degraded 30/min state.
HOST_LIMITS: dict[str, HostLimit] = {
    "graphql.anilist.co": HostLimit(rate_per_sec=25 / 60, burst=1),
    "api.jikan.moe": HostLimit(rate_per_sec=0.9, burst=2),  # 60/min, 3/s hard caps
    "danbooru.donmai.us": HostLimit(rate_per_sec=2.0, burst=2),
    "cdn.donmai.us": HostLimit(rate_per_sec=2.0, burst=2),
    "www.anime-planet.com": HostLimit(rate_per_sec=1 / 2.5, burst=1),
    "tvtropes.org": HostLimit(rate_per_sec=1 / 2.5, burst=1),
    "raw.githubusercontent.com": HostLimit(rate_per_sec=2.0, burst=2),
    "myanimelist.net": HostLimit(rate_per_sec=0.5, burst=1),  # HTML pages, same budget the character fetch has used
    "cdn.myanimelist.net": HostLimit(rate_per_sec=6.0, burst=6),  # image CDN
    "s4.anilist.co": HostLimit(rate_per_sec=4.0, burst=4),  # image CDN
    "en.wikipedia.org": HostLimit(rate_per_sec=2.0, burst=1),  # MediaWiki API (episode lists); serial requests, identified User-Agent
}
DEFAULT_LIMIT = HostLimit(rate_per_sec=0.5, burst=1)

ANILIST_URL = "https://graphql.anilist.co"
JIKAN_URL = "https://api.jikan.moe/v4"
DANBOORU_URL = "https://danbooru.donmai.us"
ANIME_PLANET_URL = "https://www.anime-planet.com"
TVTROPES_URL = "https://tvtropes.org"
OFFLINE_DB_URL = (
    "https://raw.githubusercontent.com/manami-project/anime-offline-database/master/anime-offline-database.json"
)

# Sentence embeddings of the locked personality pipeline (pipeline/common.py)
EMBED_MODEL = os.environ.get("KAZEYOMI_EMBED_MODEL", "BAAI/bge-base-en-v1.5")

# Corpus targets
TARGET_CHARACTERS = int(os.environ.get("KAZEYOMI_TARGET", "50000"))
IMAGE_TOP_N = 5000
IMAGES_PER_CHARACTER = 8


def ensure_dirs() -> None:
    for d in (RAW_DIR, DB_PATH.parent, IMAGES_DIR, EMBEDDINGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
