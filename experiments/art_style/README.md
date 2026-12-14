# Art style (experimental)

One style per show, defined by how its characters are drawn. Not approved; outputs go to `data/experiments/art_style/`
(local). Run each script with `PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/<file>`.

| Step | Files |
|---|---|
| Picture sets and embeddings (WD-EVA02, DINOv2, SigLIP 2) | `pictures.py`, `embed.py` |
| Face crops in colour and grey, pilot and full set | `faces.py` |
| Current distance: PCA-whitened grey-face features per show; staff-trained projection for comparison | `designer_metric.py` |
| Style groups: one show per franchise, tight complete-linkage groups, the rest left ungrouped | `style_clusters.py` |
| Review page and pair game (port 8773) | `review_data.py`, `game_data.py`, `app.py`, `review_page.html`, `game_page.html` |
| Earlier rounds, kept because later steps import them | `evaluate.py`, `project.py`, `clusters.py` (round 1), `show_style.py` (round 2), `character_style.py` (round 3) |

Results so far are in the top-level README, section 6.
