# Anime-level groundwork (experimental)

Shared inputs of the art style and story experiments; outputs go to `data/experiments/anime_meta/` (local).

| File | What it does |
|---|---|
| `split.py` | anime → franchise → train / validation / test, with the same held-out franchises as the character data set |
| `mal_staff.py` | staff, studio and air dates from cached MyAnimeList pages |
| `anilist_media.py` | synopsis, ranked tags, staff, relations and recommendation edges from AniList (the edges are for evaluation only) |
| `meta_common.py` | shared paths and helpers |
