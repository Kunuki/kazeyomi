"""Command-line entry point: `kazeyomi <command>` (data acquisition, results export, the review UI)."""
from __future__ import annotations

import logging

import typer
from rich.logging import RichHandler

from . import config, db

app = typer.Typer(no_args_is_help=True, help="KazeYomi: character personality and loli / shota design, read from evidence")
fetch_app = typer.Typer(no_args_is_help=True, help="Fetch raw data from a source")
report_app = typer.Typer(no_args_is_help=True, help="Reports")
app.add_typer(fetch_app, name="fetch")
app.add_typer(report_app, name="report")


@app.callback()
def _setup(verbose: bool = typer.Option(False, "-v", "--verbose")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(rich_tracebacks=False, show_path=False)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    for noisy in ("httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    config.ensure_dirs()


@app.command()
def seed() -> None:
    """Seed the anime table from anime-offline-database."""
    from .sources import offline_db

    n = offline_db.seed()
    typer.echo(f"anime rows: {n}")


@fetch_app.command("anilist-stats")
def fetch_anilist_stats() -> None:
    """Fetch popularity/titles for all anime (needed before casts)."""
    from .sources import anilist

    typer.echo(f"updated {anilist.fetch_media_stats()} anime")


@fetch_app.command("anilist")
def fetch_anilist(target: int = typer.Option(None, help="Stop after this many characters")) -> None:
    """Fetch character casts per anime in popularity order."""
    from .sources import anilist

    if db.scalar("SELECT COUNT(*) FROM anime WHERE popularity IS NOT NULL") == 0:
        anilist.fetch_media_stats()
    typer.echo(f"characters: {anilist.fetch_characters(target)}")


@fetch_app.command("mal")
def fetch_mal(limit: int = typer.Option(None, help="Max characters to fetch details for"), anime_id: int = typer.Option(None, help="only this anime's cast and characters (works without AniList)")) -> None:
    """Fetch MAL character data (HTML pages) for anime already in the database."""
    from .sources import mal

    mal.fetch_all(limit=limit, anime_id=anime_id)


@fetch_app.command("episodes")
def fetch_episodes(
    source: str = typer.Option("wikipedia", help="wikipedia | mal"),
    limit: int = typer.Option(None, help="Max anime (most popular first)"),
    max_episodes: int = typer.Option(None, help="MAL only: cap synopsis pages per anime"),
) -> None:
    """Fetch episode titles and summaries (time-indexed text for the personality evidence model)."""
    from .sources import episodes

    episodes.fetch_all(source=source, limit=limit, max_episodes=max_episodes)


@fetch_app.command("anime-planet")
def fetch_anime_planet(limit_anime: int = typer.Option(None)) -> None:
    from .sources import anime_planet

    anime_planet.fetch_all(limit_anime=limit_anime)


@fetch_app.command("tvtropes")
def fetch_tvtropes(limit_anime: int = typer.Option(None)) -> None:
    from .sources import tvtropes

    tvtropes.fetch_all(limit_anime=limit_anime)


@fetch_app.command("danbooru")
def fetch_danbooru(limit: int = typer.Option(None), images: bool = typer.Option(True), anime_id: int = typer.Option(None, help="only this anime's characters")) -> None:
    from .sources import danbooru

    danbooru.fetch_all(limit=limit, images=images, character_ids=db.characters_of_anime(anime_id) if anime_id else None)


@fetch_app.command("mal-pictures")
def fetch_mal_pictures(limit: int = typer.Option(None), workers: int = typer.Option(4, help="download threads"), anime_id: int = typer.Option(None, help="only this anime's characters")) -> None:
    """Every picture in each character's MAL gallery (official art / screenshots; fan art is not allowed there)."""
    from .sources import images

    images.fetch_mal_pictures(limit=limit, workers=workers, character_ids=db.characters_of_anime(anime_id) if anime_id else None)


@fetch_app.command("danbooru-official")
def fetch_danbooru_official(
    limit: int = typer.Option(None),
    max_per_character: int = typer.Option(0, help="0 = every official_art post"),
    workers: int = typer.Option(2, help="download threads"),
    anime_id: int = typer.Option(None, help="only this anime's characters"),
) -> None:
    """Danbooru posts tagged official_art for every character with a found tag."""
    from .sources import images

    images.fetch_danbooru_official(limit=limit, max_per_character=max_per_character, workers=workers, character_ids=db.characters_of_anime(anime_id) if anime_id else None)


@fetch_app.command("portraits")
def fetch_portraits(limit: int = typer.Option(None), workers: int = typer.Option(4), anime_id: int = typer.Option(None, help="only this anime's characters")) -> None:
    """The one AniList/MAL portrait per character (character.image_url)."""
    from .sources import images

    images.fetch_portraits(limit=limit, workers=workers, character_ids=db.characters_of_anime(anime_id) if anime_id else None)


@fetch_app.command("fancaps-meta")
def fetch_fancaps_meta(tables: bool = typer.Option(True, help="also download the per-image tables (~1.9 GB)")) -> None:
    """Metadata of the deepghs/fancaps_full screenshot mirror (needs `uv run hf auth login`)."""
    from .sources import fancaps

    files = fancaps.fetch_meta(tables=tables)
    fancaps.inspect(files)


@fetch_app.command("fancaps-select")
def fetch_fancaps_select(
    sample_every: int = typer.Option(40, help="keep every Nth frame id of every episode (0 = no uniform sample)"),
    max_per_character: int = typer.Option(0, help="cap character-tagged frames per character (0 = all)"),
    solo_only: bool = typer.Option(True, help="character frames must carry the solo tag"),
) -> None:
    """Map fancaps shows to our anime and select the screenshot subset into fancaps_* tables."""
    from .sources import fancaps

    typer.echo(fancaps.select(sample_every=sample_every, max_per_character=max_per_character, solo_only=solo_only))


@fetch_app.command("fancaps-images")
def fetch_fancaps_images(workers: int = typer.Option(8), limit: int = typer.Option(None), shard: list[int] = typer.Option(None, help="only these shards (id % 1000)")) -> None:
    """Download the selected fancaps screenshots with range requests (resumable)."""
    from .sources import fancaps

    fancaps.fetch_images(workers=workers, limit=limit, shards=tuple(shard) if shard else None)
    typer.echo(fancaps.summary())


@fetch_app.command("danbooru-assign")
def fetch_danbooru_assign(
    apply: bool = typer.Option(False, help="apply assign/reassign/reject decisions and fetch the new tag profiles"),
    apply_only: bool = typer.Option(False, help="apply the decisions already stored in danbooru_assign without recomputing"),
    limit: int = typer.Option(None),
    images: bool = typer.Option(True),
    sample: int = typer.Option(25, help="rows in the spot-check sample"),
) -> None:
    """Anime-scoped re-matching of Danbooru tags: verifies native/romaji matches, resolves ambiguous and not-found ones."""
    from .sources import danbooru_assign

    if not apply_only:
        danbooru_assign.run(limit=limit)
        out = config.DATA_DIR / "reports" / "danbooru_assign.tsv"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(danbooru_assign.report(sample=sample))
        typer.echo(out.read_text())
    if apply or apply_only:
        danbooru_assign.apply(images=images)


@app.command()
def jobs(watch: bool = typer.Option(True, "--watch/--once", help="refresh continuously or print once"), interval: float = typer.Option(10.0)) -> None:
    """Progress bars with time remaining for every fetch job (MAL, portraits, Danbooru official art, fancaps)."""
    from . import jobs as jobs_mod

    jobs_mod.watch(interval=interval, once=not watch)


@app.command()
def review(
    port: int = typer.Option(8770, help="Port to listen on"),
    host: str = typer.Option("127.0.0.1", help="Bind address"),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page in the default browser"),
) -> None:
    """Serve the review UI over the locked results (results/kazeyomi.sqlite): your shows, every character, the types."""
    from . import ui

    ui.serve(host=host, port=port, open_browser=open_browser)


@app.command()
def export(out: str = typer.Option(None, help="Output path (default: results/kazeyomi.sqlite)")) -> None:
    """Build the results database from the pipeline's published runs (data/scratch/experiments.sqlite) and the main DB."""
    from pathlib import Path

    from . import results

    path = results.export(Path(out) if out else config.RESULTS_DB)
    typer.echo(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


@app.command()
def dataset(contact: bool = typer.Option(True, "--contact/--no-contact", help="also write the contact sheet of 200 training pictures")) -> None:
    """Build the profile data set v1 from the locked results: results/dataset_v1/*.parquet and data/dataset/v1/ (dataset/README.md)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("kazeyomi_dataset_build", config.PROJECT_ROOT / "dataset" / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    s = mod.build(contact=contact)
    for split, d in s["usable_by_split"].items():
        typer.echo(f"{split}: {s['characters_by_split'][split]} characters, {d['pictures']} usable pictures of {d['characters']} characters {d['by_kind']}")


@app.command()
def resolve() -> None:
    """Re-run cross-source character resolution for unresolved records."""
    from .resolve import resolver

    resolver.resolve_pending()


@app.command()
def ranks() -> None:
    """Recompute popularity ranks."""
    from . import store

    store.recompute_ranks()
    typer.echo("ranks updated")


@report_app.command("coverage")
def report_coverage(top: int = typer.Option(10000)) -> None:
    from . import reports

    reports.coverage(top)


@report_app.command("images")
def report_images() -> None:
    """Downloaded images by source and kind."""
    from .sources import images

    for r in images.summary():
        typer.echo(f"{r['source']:10s} {r['kind'] or '-':14s} {r['n']:8d} images  {r['characters']:6d} characters")
    from .sources import fancaps

    typer.echo(f"fancaps: {fancaps.summary()}")


@report_app.command("resolution")
def report_resolution() -> None:
    from . import reports

    reports.resolution()
