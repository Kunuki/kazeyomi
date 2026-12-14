# KazeYomi

**Evidence-backed profiles of anime characters, and work towards a recommender that can say why.**

KazeYomi reads public material about anime (character bios, episode summaries, official art, screenshots, fan tags) and
turns it into structured, inspectable descriptions. Every statement the system makes about a character is stored together
with the sentence or picture that supports it, and every model is validated on franchises it never saw.

The project has three pillars. The first is finished and locked; the other two are in progress.

| Pillar | Question | Status |
|---|---|---|
| **Characters** | What is this character's personality, and what is the evidence? | Locked 2026-11-28; results for 10,727 characters in this repository |
| **Art style** | Which shows draw their characters alike? | Experimental: distance and style groups under review |
| **Story** | Which story arcs does a show consist of? | Experimental: episode data repaired, first segmenters scored |

## Results at a glance

| | |
|---|---|
| Characters profiled | 10,727 characters in 4,869 anime; 10,656 with at least one piece of evidence |
| Evidence stored | 173,113 quotes and picture items, up to four per trait pole |
| Agreement with fan wikis (never used as input) | where the model takes a clear side on a trait a wiki describes, it matches the wiki in **90%** of cases (45% same pole, 5% opposite, 46% silent; 737 traits, 2,000 characters) |
| Manual review of the locked results | 29 of 29 judged personality profiles marked right |
| Personality from a single picture, unseen franchises | AUC 0.70 for the pole of a trait, 0.74 for a personality type (0.50 = guessing) |
| Art style distance, unseen shows | finds another show by the same original creator among the 10 nearest for **48%** of shows (about 2% by chance) |

All numbers are from held-out franchises or from sources the models never read. Section 5 has the details, including
what does not work yet.

## 1. Approach

```mermaid
flowchart LR
    subgraph Collect
        A[AniList · MyAnimeList<br/>casts, bios, staff]
        B[Wikipedia · MAL<br/>episode summaries]
        C[Danbooru · MAL<br/>official art, fan tags]
        D[Screenshots<br/>uniform frames]
        E[Fandom wikis<br/>held back as reference]
    end
    subgraph Evidence
        F[Text: natural-language<br/>inference per trait]
        G[Pictures: frozen image<br/>encoders + calibrated heads]
        H[Tags: expression and<br/>eye tags by fans]
    end
    A --> F
    B --> F
    C --> G
    C --> H
    D --> G
    F --> I[Noisy-OR fusion<br/>per trait pole]
    G --> I
    H --> I
    I --> J[28 facets × 2 poles<br/>with evidence quotes]
    J --> K[16 personality types<br/>as mixtures]
    E -.validation only.-> J
```

Three principles run through the whole project:

1. **Evidence, not assertion.** A trait is only reported when a sentence or picture supports it, and that support is
   stored and shown. Silence is allowed: the model says nothing where it has nothing.
2. **Validation on unseen franchises.** The train / test split groups whole franchises (sequels, spin-offs and crossovers
   stay on one side) and was fixed before any model was fitted. Human review labels are a test set and never training
   input.
3. **Locked means locked.** Approved model code is hash-guarded (`pipeline/lock.py`). A new version is built next to the
   locked one and compared on the same characters before it can replace it.

## 2. Data collection

Everything was collected with resumable, rate-limited fetch jobs (`src/kazeyomi/sources/`, one rate limit per host, a
contact address in the User-Agent, no browser spoofing; two sources that block automated access are simply not used).

| Source | What it provides | Volume |
|---|---|---|
| anime-offline-database | anime list with cross-site ids | 34,985 anime |
| AniList (GraphQL) | casts, bios, staff, ranked tags, relations | 67,795 characters collected |
| MyAnimeList (HTML) | bios, cast and staff pages, galleries, episode summaries | |
| Wikipedia | episode summaries and arc headings | about 200,000 episode rows together with MAL |
| Danbooru, MAL galleries | official art and the tags fans put on it | 481,678 official-art pictures |
| fancaps (Hugging Face) | screenshots, uniformly sampled frames | 851,002 screenshots |
| Fandom wikis | Personality sections, arc pages | used as reference only |

Two data-quality problems were found and fixed along the way, and both mattered more than any model change:

- **Entity matching.** Matching Danbooru character tags by name alone was wrong for roughly a quarter of Japanese names.
  Matching is now anime-first, and every match is checked against the copyright tags of its own posts.
- **Picture identity.** Every picture used as evidence is checked to show the character it is filed under (face
  detection plus a character-identity embedding), and every picture carries its kind (official art, screenshot, fan
  art). Fan art is excluded as evidence because its style belongs to the fan, not the show.

The corpus that is modelled is the 10,727 most prominent characters of 4,869 anime. Raw data (about 240 GB) stays local;
the repository holds code and results.

## 3. The personality model

**Representation.** A personality is described on 28 bipolar temperament facets (cold / warm, reserved / sociable,
humble / proud, alert / sleepy, ...; full lexicon in [`docs/personality_lexicon.md`](docs/personality_lexicon.md)).
The two poles of a facet are scored separately, so a character can be both, which is exactly what types like
*tsundere* need. Sixteen fan-vocabulary personality types (tsundere, kuudere, dandere, genki, ...) are defined as
combinations of facet poles. Nothing forces a single type: profiles are mixtures.

**Evidence extraction.**

| Source | Method |
|---|---|
| Bios | Sentences are split into clauses with polarity handling (negation, antonyms, "deep down"). A frozen natural-language-inference cross-encoder (`nli-deberta-v3-large`) tests whether a clause entails a trait descriptor. Only entailment counts, and two descriptors of a pole must agree. |
| Episode summaries | The same test on sentences attributed to a character by name. |
| Pictures | Frozen anime image encoder (WD-EVA02) on whole pictures and on face / eye / mouth crops. Calibrated heads are trained on text-only labels, never on the fused result, to avoid circularity. |
| Fan tags | Expression and eye tags on the character's official art. |

**Fusion.** Per pole, evidence is combined with a noisy-OR against a standard of proof: several independent weak items
can add up, and missing evidence adds nothing (a bio that does not mention shyness is not evidence of confidence).
Each pole keeps its strongest quotes and records which source decided it.

**Example** (Kagami Hiiragi, *Lucky Star*; top type tsundere 0.81):

| Facet pole | Source | Evidence |
|---|---|---|
| Proud | bio | "Kagami [...] is a bit egotistical and is not a good cook." |
| Devoted | bio | "however, she is prone to become shy at times, hence being a tsundere character as well." |
| Otaku | episode summary | "ep 20: Kagami and Konata talk about collectible figures [...] and the relationships between otaku." |
| Energetic | episode summary | "ep 24: [...] even though Kagami is initially against it, she becomes the most enthusiastic of the bunch to do the routine." |

```sql
-- the evidence behind one character's profile
SELECT e.facet, e.pole, e.source, e.text FROM evidence e JOIN character c USING(character_id)
WHERE c.name = 'Kagami Hiiragi' ORDER BY e.strength DESC;
```

## 4. A language-model alternative

A second personality system was built on local language models (Qwen3 8B on text for all 10,727 characters, Gemma 3 12B
on text and pictures for a subset; run with Ollama on a laptop, no cloud API). Both systems were scored against the same
fan sources.

| Benchmark | Evidence model (locked) | Local LLM (Qwen3) |
|---|---|---|
| Fan-wiki traits, direction right (782) | 53% | **73%** |
| Fan-wiki traits, contradicted | 5% | **2%** |
| Fan-wiki personality type in the top 3 (60) | 37% | **62%** |
| Traits implied by fan tags on pictures (238) | **55%** | 37% |

The language model has better recall on what wikis write, largely because it answers where the evidence model stays
silent. It is worse on visually expressed traits, cannot point to a checked quote, and its answers for the two poles of
a facet were correlated until the prompt was redesigned. The evidence model was therefore the one locked. The
comparison did set the rule for the remaining pillars: a local language model may be used for prediction where it is
shown to be more accurate than the alternative on the same held-out items, and each of its claims must cite a verbatim
quote that is verified by string match. (The code of this comparison is not part of the repository, which holds
approved models only.)

## 5. Validation

**Against fan wikis.** Personality sections of Fandom wikis were never model input. For the 2,000 most prominent
characters, 737 traits that a wiki describes clearly were compared with the model:

| Same pole | Leaning the same way | Silent | Opposite pole |
|---|---|---|---|
| 45% | 3% | 46% | 5% |

The model is precise but incomplete: it rarely contradicts the wiki, and its main weakness is coverage.

**By hand.** After locking, 29 personality profiles were judged in the review UI: 29 right, 0 wrong.
This is a small sample and it was not blind, so it is a sanity check, not a benchmark.

**By a model that sees only a picture.** If the profiles were noise, nothing could predict them from independent
input. A small head on a frozen image embedding, trained on 71,762 pictures of 6,562 characters and tested on one
random picture per character from held-out franchises (2,861 characters):

| Task | AUC |
|---|---|
| Which pole of a trait | 0.70 |
| Personality type pronounced or absent | 0.74 |
| Look-coded traits (cheerful, sociable, reserved, otaku, cruel) | 0.75–0.88 |
| Conduct and ability traits (sharp, loyal, diligent) | 0.52–0.61 |

Traits that designers draw into a character can be read from one picture; traits that only show in behaviour cannot.
About ten variations (face crops, fine-tuning the encoder, other encoders) stayed at 0.68–0.71, so the limit is the picture.

**Known limits.** The model is silent on 46% of wiki-described traits. The wiki's personality type is in the model's
top three for only 37% of characters, and *tsundere* is the weakest type, since it rests on a contrast that bios state
indirectly. Characters with short bios get sparse profiles (1,371 of 10,727).

## 6. In progress: art style

Goal: one style per show that reflects **how its characters are drawn**, not colour, backgrounds or subject matter.
Four rounds, each reviewed by eye on a purpose-built review page:

| Round | Representation | Outcome |
|---|---|---|
| 1 | Frame embeddings, learned same-show projection, k-means | clusters followed subject matter (mecha, school uniforms) |
| 2 | One vector per show; content tags regressed out; measured colour and line statistics | clusters followed palette |
| 3 | Face crops in greyscale, cast-balanced show means | closer, but forced clusters stayed mixed |
| 4 | 76,899 grey face crops of 2,074 shows; PCA-whitened DINOv2 + SigLIP 2 features; tight complete-linkage groups, shows without close relatives left ungrouped | recognisable groups |

Finding a ground truth was the hard part. The check that works: *does the distance bring together shows from different
franchises by the same original creator?* On held-out shows:

| Distance | Same original creator in the 10 nearest (88 shows) | A sequel of the same franchise in the 10 nearest (156 shows) |
|---|---|---|
| Whitened grey-face features, untrained | **48%** | **90%** |
| Projection trained on shared staff | 35% | 82% |
| Chance | about 2% | |

Two results were unexpected. Whitening is the single step that matters (without it, mean average precision drops to a
third). And supervised training on staff labels makes the distance worse: it memorises the training shows, and the
anime's character designer turned out not to be a style label at all (17% under every distance), because designers
adapt to the source material. Within the resulting groups, 37% of show pairs share an original creator against 1% by
chance. Currently 151 groups cover 535 of 1,662 franchises; pairwise human judgements ("same style / slightly
different / very different") are being collected to score and improve the distance.

## 7. In progress: story

Goal: decompose a show into story arcs that are described in enough detail to match arcs across shows.

- Episode lists were rebuilt for 2,763 anime: one list per season, duplicates removed, arc headings kept.
- Reference arcs come from 32 Fandom wikis (348 arcs over 3,357 episodes), split by franchise.
- A change-point segmenter over episode embeddings reaches boundary F1 0.69 within one episode (0.37 exact) on held-out
  wikis, against 0.66 (0.27) for evenly spaced cuts. That is only modestly better than the baseline, so a trained
  boundary classifier and a local language model are the next candidates.

## 8. Repository

| Path | Content |
|---|---|
| [`results/`](results/) | `kazeyomi.sqlite` (47 MB): characters, facet scores, evidence quotes, type scores, nearest characters, review marks. Schema in [`results/README.md`](results/README.md) |
| [`pipeline/`](pipeline/) | The locked model code as numbered steps, with its runbook. Besides the personality model it holds a second locked model, a character-design classifier, documented there |
| [`src/kazeyomi/`](src/kazeyomi/) | Data acquisition, database layer, results export, review UI |
| [`dataset/`](dataset/) | A training data set derived from the locked results, with a data card |
| [`docs/`](docs/) | The personality lexicon |
| [`tests/`](tests/) | `uv run pytest` |
| [`experiments/`](https://github.com/Kunuki/kazeyomi/tree/experiments/experiments) | Branch `experiments`: picture → profile reader, art style, story. Not yet approved, so not on `main` |

## 9. Running it

    uv sync --all-extras
    uv run kazeyomi review        # browse the results at http://127.0.0.1:8770
    uv run pytest

The review UI lists every character with its type mixture, each facet with its evidence, and the nearest characters,
and it records right / wrong marks. It runs from the results database alone.

Rebuilding from scratch means collecting the data (`./fetch_all.sh` and the `kazeyomi fetch ...` commands, days at
polite rates; set `KAZEYOMI_CONTACT` to identify yourself), running `pipeline/run_personality.sh` (days on a laptop),
and `uv run kazeyomi export`. The runbook is in [`pipeline/README.md`](pipeline/README.md).

Everything was developed and run on one laptop (Apple M-series, 16 GB).

## Data and attribution

Character and anime metadata come from AniList, MyAnimeList, Wikipedia, Fandom wikis, Danbooru and the
anime-offline-database. This repository contains derived results and short evidence quotes, not the source pictures or
full source texts. All characters and works belong to their respective owners.
