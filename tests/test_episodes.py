"""Episode summary parsers (Wikipedia rendered tables, MAL episode pages)."""
from kazeyomi.sources import episodes

WIKI = """
<table class="wikitable plainrowheaders wikiepisodetable">
<tr><th>No.</th><th>Title</th></tr>
<tr class="vevent"><th>1</th><td class="summary">"To You, in 2000 Years"<br/>Transliteration: "Ni Sen Nen Go no Kimi e"</td><td>April 7, 2013</td></tr>
<tr class="expand-child"><td class="description" colspan="3">Eren Yeager lives in Shiganshina.[1] The Colossal Titan appears.</td></tr>
<tr class="vevent"><th>2</th><td class="summary">"That Day"</td><td>April 14, 2013</td></tr>
<tr class="expand-child"><td class="description" colspan="3">The refugees flee.</td></tr>
<tr class="vevent"><th>1</th><td class="summary">"Beast Titan"</td><td>April 1, 2017</td></tr>
<tr class="expand-child"><td class="description" colspan="3">Season two begins.</td></tr>
</table>
"""

MAL_EP = """
<html><body><div class="pt8 pb8"><h2 class="fw-b">#1 -To You</h2></div>
<div class="pt8 pb8"><h2 class="fw-b">Synopsis</h2>
   Eren is a boy. <br />
<br />
(Source: Wikia)
</div><div>other</div></body></html>
"""

MAL_LIST = """
<table><tr><td class="episode-title" data-sort-key="episode-title">Episode Title</td></tr>
<tr><td class="episode-title fs12"><a href="https://myanimelist.net/anime/16498/Shingeki_no_Kyojin/episode/1" class="fl-l fw-b ">To You</a></td></tr>
<tr><td class="episode-title fs12"><a href="https://myanimelist.net/anime/16498/Shingeki_no_Kyojin/episode/2" class="fl-l fw-b ">That Day</a></td></tr></table>
"""


def test_parse_wikipedia_episodes_with_season_restart():
    rows = episodes.parse_wikipedia_episodes(WIKI)
    assert [r["number"] for r in rows] == [1.0, 2.0, 3.0]  # second table restarts at 1 -> continued numbering
    assert rows[0]["title"] == "To You, in 2000 Years"
    assert rows[0]["synopsis"] == "Eren Yeager lives in Shiganshina. The Colossal Titan appears."  # reference marker stripped
    assert rows[2]["synopsis"] == "Season two begins."


def test_parse_mal_pages():
    lst = episodes.parse_mal_episode_list(MAL_LIST)
    assert [e["number"] for e in lst] == [1.0, 2.0] and lst[1]["title"] == "That Day"
    assert episodes.parse_mal_episode_synopsis(MAL_EP) == "Eren is a boy."


def test_wikipedia_candidates():
    c = episodes.wikipedia_candidates("Shingeki no Kyojin", "Attack on Titan", ["AoT"])
    assert c[0] == "List of Attack on Titan episodes" and "Attack on Titan" in c and "List of Shingeki no Kyojin episodes" in c
