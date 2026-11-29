"""Name normalization for cross-source character matching."""
from __future__ import annotations

import re
import unicodedata

from unidecode import unidecode

_PUNCT = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")
_PAREN = re.compile(r"\([^)]*\)")
_HONORIFICS = {"san", "kun", "chan", "sama", "sensei", "senpai", "dono"}


def is_cjk(text: str) -> bool:
    return any("CJK" in unicodedata.name(ch, "") or "HIRAGANA" in unicodedata.name(ch, "") or "KATAKANA" in unicodedata.name(ch, "") for ch in text)


def normalize(name: str) -> str:
    """Lowercase ASCII, no punctuation, single-spaced. 'Ackerman, Levi' -> 'ackerman levi'."""
    name = _PAREN.sub(" ", name)
    name = unidecode(name).lower()
    name = name.replace("ou", "o").replace("uu", "u").replace("oo", "o")  # romaji long-vowel variants
    name = _PUNCT.sub(" ", name)
    return _SPACES.sub(" ", name).strip()


def token_key(name: str) -> str:
    """Order-independent key: sorted tokens minus honorifics. 'Levi Ackerman' == 'Ackerman, Levi'."""
    toks = [t for t in normalize(name).split() if t not in _HONORIFICS]
    return " ".join(sorted(toks))


def normalize_native(name: str) -> str:
    """Strip spaces/middle dots from CJK names so 'リヴァイ・アッカーマン' == 'リヴァイアッカーマン'."""
    return re.sub(r"[\s・･·＝=]", "", unicodedata.normalize("NFKC", name))


def variants(name: str, aliases: list[str] | None = None) -> set[str]:
    out = {token_key(name)}
    for a in aliases or []:
        if a and not is_cjk(a):
            out.add(token_key(a))
    out.discard("")
    return out
