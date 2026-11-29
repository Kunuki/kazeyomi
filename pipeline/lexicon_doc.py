"""Regenerate docs/personality_lexicon.md from pipeline/lexicon_curated.json (the reviewable lexicon document)."""
import json
from pathlib import Path

lex = json.loads((Path(__file__).resolve().parent / "lexicon_curated.json").read_text())
out = ["# Personality lexicon (curated) — review document", "", "Generated from `pipeline/lexicon_curated.json` by `pipeline/lexicon_doc.py`; edit the JSON, re-run the generator and `09_curated_lexicon.py`.", "", lex["_about"], "", "## Facets", "",
       "Each facet is bipolar. A character's facet score is the mean z-score of the high-pole words minus the mean of the low-pole words (0 = corpus average). A negated clause about one pole credits the other pole.", ""]
for f, v in lex["facets"].items():
    out += [f"### {f.replace('_', ' ')}", "", v.get("description", ""), "", f"- **High pole** ({v.get('high_means', '')}): " + ", ".join(v["high"]), f"- **Low pole** ({v.get('low_means', '')}): " + ", ".join(v["low"]), ""]
out += ["## Dere types (defined on the facets)", "", lex["dere_types"].get("_about", ""), ""]
for k, v in lex["dere_types"].items():
    if k.startswith("_"):
        continue
    out += [f"- **{k}**: {v.get('description', '')} Terms: " + " AND ".join("{" + ", ".join(g) + "}" for g in v["groups"])]
o = lex.get("outside_the_lexicon", {})
if o:
    out += ["", "## Tracked outside the lexicon", "", o.get("_about", ""), "", "- Structured from bios: " + "; ".join(o.get("structured_from_bios", [])), "- Image design features: " + "; ".join(o.get("image_design_features", [])), "- Excluded on purpose: " + "; ".join(o.get("excluded_on_purpose", [])), ""]
Path("docs").mkdir(exist_ok=True)
Path("docs/personality_lexicon.md").write_text("\n".join(out))
print("written docs/personality_lexicon.md")
