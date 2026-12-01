# Profile data set v1 (data card)

The locked results of the 10,727 characters (personality and loli / shota design, locked 2026-11-28) arranged as training data
for the picture ↔ profile experiments, with the pictures that show exactly one character. Built by one script from the locked
results; nothing in `pipeline/` or `results/kazeyomi.sqlite` changes, and every input is opened read-only.

    uv run kazeyomi dataset              # about 15 s; or: uv run python dataset/build.py [--no-contact]

## Read this first: two circularities

1. **The fused personality already contains picture evidence from these same embeddings.** The locked fusion
   (`pipeline/11_evidence_fuse.py`) adds picture items from `pipeline/12_evidence_image.py`: logistic heads on the WD-EVA02 and
   CCIP embeddings of identity-checked official art, trained on text-only labels, fused with reliability 0.10–0.19, and fan tag
   items (`12b_evidence_tags.py`). The text-only and fused poles differ in 53,252 of the 600,712 pole cells. A picture model
   trained on the fused poles partly reads the pipeline's own picture heads back.
2. **The loli / shota result is mostly a picture model on these embeddings** (model F: a per-image head on WD-EVA02 pre-logits,
   plus the character's own fan counts). Predicting it from a picture is the model reading itself back.

The **text-only poles** (`text_*`: bios and episode summaries, no picture and no fan-tag evidence) are the honest personality
target for anything that reads pictures.

## Files

| file | rows | size | where |
|---|---|---|---|
| `results/dataset_v1/characters.parquet` | 10,727 characters | 0.14 MB | tracked |
| `results/dataset_v1/labels.parquet` | 10,727 characters × 161 columns | 1.4 MB | tracked |
| `results/dataset_v1/splits.parquet` | 1,297 franchises | 0.02 MB | tracked |
| `data/dataset/v1/images.parquet` | 1,017,358 pictures | 19 MB | local (git-ignored) |
| `data/dataset/v1/summary.json` | every count on this page | | local |
| `data/dataset/v1/contact_train.jpg` | 200 random usable training pictures, face box in red | | local |

The pictures themselves stay under the local `data/images/`; `local_path` is relative to the repository root.

## Inputs (read-only)

- `results/kazeyomi.sqlite`: character, facet_score, dere_score, personality, loli_design, show / show_character, anime.
- `data/db/anime.sqlite`: `image` (pictures, Danbooru tags, rating), `fancaps_image` (screenshot rating, the provider's face
  count), `fancaps_image_character` (frame ↔ character links).
- The locked pipeline's working data under `data/scratch/dere/`: `char_ids.json`, `facet_evidence_{high,low,textonly}.npy`,
  `evidence_image.parquet`, `evidence_tags.parquet`, `evidence_reliability.json`, the embedding indexes
  `emb/{wd_eva02_mps,danbooru_solo}/index_*.parquet` (read with `pipeline/imgfeat.py`), the face detections
  `parts/index_*.parquet` (23_parts.py) and `loli_v3/parts_ccip/index_v3_*.parquet` (101_v3_identity.py), the identity check
  `loli_v3/parts_ccip/identity.parquet`, the franchise split `loli_v3/split.json`, the picture-only loli score
  `loli_v3/design_Fprior.json`; and `pipeline/focus_shows.json`.
- The WD tagger's tag list (`selected_tags.csv`, local Hugging Face cache) to tell character tags in screenshot tags.

## characters.parquet

| column | meaning |
|---|---|
| `character_id` | the results DB id |
| `name` | display name |
| `presentation` | `female` / `male`: how the character appears, as the loli / shota table records it (`loli_design.presented`) |
| `franchise` | franchise key of the character's most popular anime (AniList franchise relations + base titles, `pipeline/100_v3_split.py`) |
| `split` | `train` / `validation` / `test` (by franchise, below) |
| `usable_pictures`, `usable_official_art`, `usable_screenshots`, `usable_fan_art` | usable pictures of the character |

## labels.parquet

One row per character, dense: a facet or type the results DB leaves out (no evidence) is 0 here.

| columns | meaning |
|---|---|
| `fused_<facet>_high`, `fused_<facet>_low` (56) | the locked pole evidence 0–1 (`facet_score.high` / `.low`): fused from bios, episode summaries, pictures and fan tags. Both poles can be high (a contrast) |
| `text_<facet>_high`, `text_<facet>_low` (56) | the same poles from bios and episode summaries only (below) |
| `dere_<type>` (16) | the locked dere type score 0–1 (`dere_score.score`) |
| `dere_pct_<type>` (16) | its percentile among the characters with any evidence for the type (0 when none) |
| `top_type`, `top_score`, `second_type`, `second_score` | the strongest two types (results `personality`) |
| `profile_shape` | `pure` / `dual` / `mixed` / `sparse` (a shape, not a grade) |
| `n_pronounced` | fused poles ≥ 0.7 |
| `loli_p` | loli / shota design probability (model F); null for no evidence and most non-humanoid characters |
| `loli_state` | `loli-like` (p ≥ 0.8) / `uncertain` (0.2–0.8) / `not loli-like` / `elderly design` / `non-humanoid` / `no evidence` |
| `loli_call` | `loli` or `shota` (by presentation) when loli-like, else the state |
| `loli_picture_only_p` | the picture-only system of model F (`design_Fprior.json`: fan-trained picture head, base-rate calibrated, no fan counts of the character) |
| `loli_pictures_read` | pictures the loli model read for the character |
| `loli_fan_posts`, `loli_fan_tagged`, `loli_fan_share` | the character's Danbooru posts, those fans tag loli / oppai_loli / shota, and the share |
| `loli_recorded_gender`, `loli_crossing` | recorded gender; whether look and recorded gender differ |

**Text-only poles.** The locked fusion is a noisy-OR per pole, so `1 − fused = (1 − text) × (1 − non-text)`, where non-text is
the product over the picture items and fan-tag items of `(1 − reliability × strength)` with the fuser's reliabilities
(`evidence_reliability.json`; fan tags 0.5). The builder inverts it and checks `text_high − text_low` against the fuser's own
text-only array (`facet_evidence_textonly.npy`): largest difference 9 × 10⁻⁸ before rounding to 3 decimals, as the results DB
rounds. Where a character has no picture or tag item the text-only and fused poles are equal.

Facets (`<facet>` key: low pole / high pole): warmth Cold / Warm, sociability Reserved / Sociable, energy Low-key / Energetic,
cheerfulness Gloomy / Cheerful, dominance Timid / Dominant, temper Even-tempered / Hot-tempered, expressiveness Stoic /
Expressive, anxiety Composed / Anxious, mischief Proper / Mischievous, diligence Slack / Diligent, wit Slow / Sharp, pride Humble /
Proud, competitiveness Easygoing / Competitive, attachment Detached / Devoted, flirtation Chaste / Flirtatious, stubbornness
Flexible / Stubborn, maturity Childish / Mature, eccentricity Conventional / Eccentric, openness_of_feelings Guarded / Open-hearted,
cruelty Kind / Cruel, loyalty Fickle / Loyal, lewdness Prim / Lewd, otaku Mainstream / Otaku, chuunibyou Grounded / Delusions of
grandeur, laziness Industrious / Lazy, ponkotsu Competent / Hapless, sleepiness Alert / Sleepy, smugness Modest / Smug.

Dere types (`<type>`): tsundere, yandere, kuudere, dandere, deredere, bakadere, himedere, kamidere, sadodere, undere, genki,
oujidere_ojou (`oujidere/ojou`), ponkotsu, mesugaki, tennen, chuunibyou. Definitions: results DB `dere_type`.

## splits.parquet

`franchise`, `split`, `reason`, `n_characters`, `n_usable_pictures`. A character has exactly one franchise, so no character and no
franchise is in two splits (checked by the builder and in `tests/test_dataset.py`).

- **test**: the franchises held out by the loli v3 split (`split.json`, fixed before any fitting: a hash of the franchise key,
  20%) and every franchise of the reviewer's focus and contrast shows (the characters listed under a show in the results DB and
  every character credited in an anime matching `focus_shows.json`; all were already in the v3 hold-out). Never train or tune on
  it; the reviewer's labels are test data only.
- **validation**: 10% of the other franchises, the ones with the smallest SHA-256 of `kazeyomi_dataset_v1:validation:<key>`
  (a fixed draw that looks at no result).
- **train**: the rest.

| split | franchises | characters | usable pictures | characters with a usable picture | official art | screenshots |
|---|---|---|---|---|---|---|
| train | 925 | 6,858 | 34,227 | 6,560 | 31,935 | 2,292 |
| validation | 103 | 772 | 3,702 | 736 | 3,528 | 174 |
| test | 269 (256 held out, 11 focus, 2 contrast) | 3,097 | 12,894 | 2,861 | 11,982 | 912 |

570 characters have no usable picture. Usable pictures per character: median 4, 90th percentile 8, most 63.

## images.parquet

One row per picture of a scored character (`image` rows of kind official_art, fan_art, screenshot), usable or not.

| column | meaning |
|---|---|
| `image_id`, `character_id`, `kind`, `source`, `local_path`, `source_url`, `width`, `height` | from the main DB |
| `rating` | `g` (general) / `s` (sensitive): Danbooru official art and screenshots (fancaps); null where unknown (MAL, AniList, fan art) |
| `tags_solo`, `tags_reason` | do the tags agree on one character (null: no tags), and the first disagreeing tag |
| `tagger_p_solo`, `tags_from_tagger` | the WD-EVA02 tagger's `solo` probability from the stored embedding (NaN without one); whether it stood in for missing tags (MAL, AniList) |
| `n_character_tags` | Danbooru character tags; screenshots: the tagger's character tags |
| `n_linked_characters` | characters in the main DB linked to the same picture (same source and URL) |
| `n_faces_provider` | screenshots only: the face count the fancaps data set ships (not used by the rules) |
| `emb_store`, `emb_shard`, `emb_row`, `has_embedding` | WD-EVA02 pre-logits (1024-d float16) at `data/scratch/dere/emb/<emb_store>/emb_<shard:04d>.npy`, row `emb_row`; store `dataset_features`: `data/dataset/features/emb/` (`build.emb_file`) |
| `face_checked`, `n_faces`, `face_pass` | our face detection (imgutils `detect_faces`, run by 23_parts.py, 101_v3_identity.py, or `dataset_features` = dataset/features.py) and its face count |
| `face_x1`, `face_y1`, `face_x2`, `face_y2` | the face box in original pixels (detector box widened by 8%): the identity-verified face where there is one, else the dominant detected face |
| `identity`, `identity_dist` | v3 identity check (CCIP): `matched` / `dropped` / `noref` / null (not checked), and the CCIP distance to the character's reference |
| `solo`, `capped`, `usable`, `reason` | the rules below; `reason` is the first rule a picture fails (null when usable) |
| `split` | the character's split |

## The rules

**One character per picture (the reviewer's rule).** A picture is solo when all of these hold:

1. our face detector finds exactly one face (`n_faces == 1`);
2. where tags exist (Danbooru, screenshots) they agree: `solo` is present or the count tags name exactly one person (`1girl`,
   `1boy` or `1other` alone); the count tags claim at most one person (`1boy 1girl` together is two; `2girls` … `6+boys` and
   `multiple_girls` / `multiple_boys` / `multiple_others` count as several); none of `everyone`, `group_picture`, `group_hug`,
   `group_pose`, `group_profile`, `group_battle`, `group_cosplay`, `group_nudity`, `group_costume_switch`, `crowd`, `couple`,
   `hetero`, `yuri`, `yaoi`, `twins`, `siblings`, `sisters`, `brothers`, `solo_focus`, `dual_persona`, `multiple_persona`, `clone`,
   `multiple_crossover`, `multiple_riders`; and at most one character tag (Danbooru: exactly one; screenshots: the tagger's
   character tags, 0 or 1). The list was chosen from the count and group tags that occur in the data;
3. the picture is linked to one character only (a Danbooru post tagged with two characters, a screenshot frame linked to two).

MAL and AniList pictures have no tags: the WD-EVA02 tagger's own `solo` probability, computed from the stored embedding with the
tagger's classification head (local weights), stands in for them: below 0.5 the picture is not solo (added 2026-12-01). Why: on 300
random usable pictures about 4 showed a second figure next to the one detected face (a crowd behind the character, a second head at
the edge, a ghosted second figure); the tagger rule caught the 3 untagged ones (MAL / AniList), flagging 8 untagged pictures in
all. Human Danbooru tags beat the tagger (its 2 Danbooru flags in the sample were single characters), and a head count (≥ 2 heads)
caught only 2 of the 4 with 3 false flags, so neither is used. The rule removes 534 AniList and 2,168 MAL face-checked pictures
(1,659 that were usable). Every screenshot in the main DB already carries `solo` (the fancaps import selected solo frames).

**Identity.** Only pictures whose face passes the v3 identity check (`identity == "matched"`): the CCIP feature of the face is
within the library's same-character threshold of the character's reference (its portrait faces grown with agreeing single-face
pictures; faces under 48 px cannot match).

**Screenshot cap.** At most 150 usable screenshots per character, a random sample fixed by the seed (20261201), taken after the
solo and identity rules. With the current features no character has more than 48 face-checked screenshots (41 usable), so the cap removes none.

**Usable** = face-checked, solo, identity matched, not capped, file on disk. Non-solo pictures stay in the table, flagged.

## What the rules remove, per source

| kind / source | pictures (characters) | face-checked | solo rule removes: pictures (characters left with none) | identity removes | usable (characters) |
|---|---|---|---|---|---|
| official art / AniList | 10,371 (10,371) | 10,369 | 1,507 (1,507): tagger 534, faces 973 | 421 (421) | 8,441 (8,441) |
| official art / MAL | 54,453 (10,477) | 44,891 | 5,505 (535): tagger 2,168, faces 3,337 | 4,234 (34) | 35,152 (9,908) |
| official art / Danbooru | 211,880 (6,313) | 39,343 | 33,223 (3,582): tags 32,049, link 547, faces 627 | 2,268 (669) | 3,852 (2,057): g 1,727, s 2,125 |
| screenshot / fancaps | 718,970 (788) | 7,910 | 2,426 (56): tags 343, faces 2,083 | 2,106 (206) | 3,378 (526): g 1,880, s 1,498 |
| fan art / Danbooru | 21,684 (3,673) | 0 | – | – | 0 |

Usable: 50,823 pictures of 10,157 characters (52,482 before the tagger rule).

## Pictures without the features the rules need

Only pictures that went through the locked pipeline's face detection and identity check can be judged. Not checked, although
their tags agree and one character is linked:

- **Danbooru official art**: 34,132 solo-tagged posts of 2,418 characters (31,696 already embedded in the `danbooru_solo` store).
  The rest of Danbooru official art fails the tag rule anyway.
- **Fan art**: 20,309 solo-tagged posts of 3,564 characters, all embedded; never face-checked.
- **MAL**: 9,562 pictures of 2,456 characters, neither embedded nor face-checked (the embedding pass capped official art at 24 per
  character).
- **Screenshots**: 711,060 frames never face-checked; 520,175 have the provider's one face, solo tags and one link (730 characters,
  83,093 after the 150 cap, 299,006 general-rated).

Measured on this Mac: face detection about 19 pictures/s, CCIP identity feature about 7 faces/s (CPU, ONNX), WD-EVA02 embedding
about 3 pictures/s in float32, 8.6 with float16 autocast (MPS).

**Adding checks (`dataset/features.py`, background job, resumable).** For the general-rated solo-tagged Danbooru official art
(16,773 posts) and the general-rated solo screenshots (per character in the cap order, until the 150-per-character cap is filled),
it runs the locked pipeline's face detection and the identity check against the **locked references** (each character's reference
rebuilt exactly as the v3 identity run built it; the rebuild reproduces all 82,286 locked verdicts), then embeds the pictures that
pass with WD-EVA02 (float16 autocast, cosine to float32 ≥ 0.99999). Output under `data/dataset/features/`; `build.py` picks it up
(`--no-features` ignores it). The tables committed with this card were built without it.

## For the generative pilot (Stage 2)

Every usable picture has a face box. General-rated usable pictures: AniList 8,441 and MAL 35,152 portraits (no rating stored;
character portraits), Danbooru official art 1,727 (`g`), screenshots 1,880 (`g`).

## Reproducing

`SEED = 20261201`, `SCREENSHOT_CAP = 150`, `VAL_SHARE = 0.10` in `dataset/build.py`. The build is deterministic: the same inputs
give the same tables. `tests/test_dataset.py` checks the solo rule, the identity filter, the cap, the franchise split, the
text-only inversion, the label shapes, and the labels of 20 random characters against the results DB.
