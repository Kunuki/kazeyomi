"""Coverage and resolution reports (printed as rich tables)."""
from __future__ import annotations

from rich.console import Console
from rich.table import Table

from . import db

console = Console()


def coverage(top: int = 10000) -> None:
    total = db.scalar("SELECT COUNT(*) FROM character WHERE rank <= ?", (top,)) or 0
    t = Table(title=f"Coverage of top {top} characters (n={total})")
    t.add_column("facet")
    t.add_column("characters", justify="right")
    t.add_column("%", justify="right")

    def row(label: str, sql: str) -> None:
        n = db.scalar(sql, (top,)) or 0
        t.add_row(label, str(n), f"{100 * n / total:.1f}" if total else "-")

    row("AniList bio", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN character_text x ON x.character_id=c.character_id AND x.source='anilist' WHERE c.rank<=?")
    row("MAL linked", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN character_source s ON s.character_id=c.character_id AND s.source='mal' WHERE c.rank<=?")
    row("MAL bio", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN character_text x ON x.character_id=c.character_id AND x.source='mal' WHERE c.rank<=?")
    row("any bio", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN character_text x ON x.character_id=c.character_id WHERE c.rank<=?")
    row("Anime-Planet tags", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN character_tag g ON g.character_id=c.character_id AND g.source='anime_planet' WHERE c.rank<=?")
    row("TV Tropes tropes", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN character_trope g ON g.character_id=c.character_id WHERE c.rank<=?")
    row("Danbooru tag profile", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN character_tag g ON g.character_id=c.character_id AND g.source='danbooru' WHERE c.rank<=?")
    row("images", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN image i ON i.character_id=c.character_id WHERE c.rank<=?")
    row("LLM analysis done", "SELECT COUNT(DISTINCT c.character_id) FROM character c JOIN analysis a ON a.character_id=c.character_id AND a.status='done' WHERE c.rank<=?")
    console.print(t)
    console.print(f"total characters: {db.scalar('SELECT COUNT(*) FROM character')}, anime with casts: "
                  f"{db.scalar('SELECT COUNT(DISTINCT anime_id) FROM character_anime')}")


def resolution() -> None:
    t = Table(title="Cross-source resolution")
    t.add_column("source")
    t.add_column("method")
    t.add_column("n", justify="right")
    for r in db.all_rows("SELECT source, match_method, COUNT(*) n FROM character_source GROUP BY source, match_method ORDER BY source, n DESC"):
        t.add_row(r["source"], r["match_method"] or "-", str(r["n"]))
    for r in db.all_rows("SELECT source, COUNT(*) n FROM unresolved GROUP BY source"):
        t.add_row(r["source"], "UNRESOLVED", str(r["n"]))
    console.print(t)
    console.print("sample of fuzzy matches (verify by eye):")
    for r in db.all_rows(
        "SELECT c.canonical_name, s.source, s.source_id, s.match_score, "
        "(SELECT alias FROM character_alias a WHERE a.character_id=c.character_id AND a.source=s.source LIMIT 1) src_name "
        "FROM character_source s JOIN character c ON c.character_id=s.character_id WHERE s.match_method='fuzzy' ORDER BY RANDOM() LIMIT 15"
    ):
        console.print(f"  {r['canonical_name']!r:40} <- {r['source']}:{r['source_id']} {r['src_name']!r} ({r['match_score']:.2f})")
