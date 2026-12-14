# Story arcs (experimental)

Decomposes shows into story arcs. Not approved; outputs go to `data/experiments/story/` (local).

| File | What it does |
|---|---|
| `episodes.py` | rebuilds episode lists from cached Wikipedia and MAL pages: one list per season, duplicates removed, arc headings kept |
| `fandom_arcs.py`, `fandom_reference.py` | arc pages of Fandom wikis mapped onto those episode lists as reference arcs |
| `segment.py` | arc segmenters (season, even cuts, change points) scored against the reference on held-out franchises |

Results so far are in the top-level README, section 7.
