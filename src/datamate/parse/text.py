from __future__ import annotations

import re
import unicodedata

_INGREDIENT_SEP = re.compile(r"\s*(?:[+,;/&]|\bvà\b|\bva\b)\s*", re.IGNORECASE)


# "11/25", "th3-26": a second number above 12 cannot be a month, so it is a year.
_MONTH_SHORT_YEAR = re.compile(r"(?<![\d/])(?<!\d[.,])(1[0-2]|0?[1-9])([/-])(1[3-9]|[2-9]\d)(?![\d/])(?![.,]\d)")


def normalize_label(raw: str | None) -> str | None:
    if raw is None or not isinstance(raw, str):
        return None
    s = unicodedata.normalize("NFC", raw).replace("\xa0", " ").strip()
    if not s:
        return None
    return " ".join(s.casefold().split())


def expand_short_years(text: str) -> str:
    """Write two-digit years in full ("th 11/25" -> "th 11/2025") so the parser does
    not read them as a day of the month."""
    return _MONTH_SHORT_YEAR.sub(lambda m: f"{m[1]}{m[2]}20{m[3]}", text)


# "T4/2025", "th3-2026": a letter abbreviation of "tháng" before month/year. A bare "T2"
# can mean a weekday (thứ 2), so the one-letter form needs the year.
_T_MONTH_YEAR = re.compile(r"(?<![\w])[Tt](?:hg|h)?\s?(1[0-2]|0?[1-9])(?=[/-]\d{4}(?![\d/]))")
# "th3", "thg 11": the two-letter forms name a month even without a year.
_TH_MONTH = re.compile(r"(?<![\w])[Tt]hg?\s?(1[0-2]|0?[1-9])(?![\d\w])(?![.,]\d)")


# "3-2026": month and year joined by a dash (a day would need three numbers).
_DASH_MONTH_YEAR = re.compile(r"(?<![\d/.-])(1[0-2]|0?[1-9])-(\d{4})(?![\d/-])")


def spell_month_abbrev(text: str) -> str:
    """Write "T4/2025", "th3", "3-2026" as "tháng 4/2025", "tháng 3", "tháng 3/2026" so
    the parser does not read them as a quarter, a weekday or a day. Run after
    `expand_short_years`."""
    text = _T_MONTH_YEAR.sub(lambda m: f"tháng {m[1]}", text)
    text = _TH_MONTH.sub(lambda m: f"tháng {m[1]}", text)

    def dash(m: re.Match[str]) -> str:
        named = text[: m.start()].rstrip().casefold().endswith("tháng")
        return f"{'' if named else 'tháng '}{m[1]}/{m[2]}"

    return _DASH_MONTH_YEAR.sub(dash, text)


# "bữa qua", "bua qua", "hqua": hôm qua; "bữa nay", "hnay": hôm nay.
_DAY_WORDS = (
    (re.compile(r"(?<![\w])(?:b[uưữửứừự]a|bủa)\s+qua(?![\w])|(?<![\w])hqua(?![\w])", re.IGNORECASE), "hôm qua"),
    (re.compile(r"(?<![\w])(?:b[uưữửứừự]a|bủa)\s+nay(?![\w])|(?<![\w])hnay(?![\w])", re.IGNORECASE), "hôm nay"),
)


def spell_day_words(text: str) -> str:
    """Write the regional and short day words ("bữa qua", "hqua", "hnay") as
    "hôm qua" / "hôm nay"."""
    for pattern, plain in _DAY_WORDS:
        text = pattern.sub(plain, text)
    return text


# Telex typing left as letters ("ddown", "tieenf", "thangs"): the marks become plain
# letters and the tone letter goes, giving the unaccented word ("don", "tien", "thang").
_ONSET = "(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnpqrstvx])?"
_NUCLEUS = (
    "(?:uye|uya|uay|uoi|uou|oai|oay|oao|oeo|ieu|yeu|ai|ao|au|ay|eo|eu|ia|ie|iu|oa|oe|oi|ua|ue|ui|uo|"
    "uy|ye|a|e|i|o|u|y)"
)
_SYLLABLE = re.compile(rf"^{_ONSET}{_NUCLEUS}(?:ch|ng|nh|[cmnpt])?$")
_TELEX_MARKS = (("dd", "d"), ("aa", "a"), ("aw", "a"), ("ee", "e"), ("oo", "o"), ("ow", "o"), ("uw", "u"))
_WORD = re.compile(r"(?<![\w])[a-z]+(?![\w])")


def _untelex(word: str) -> str:
    if _SYLLABLE.match(word):
        return word
    plain = word
    for marked, letter in _TELEX_MARKS:
        plain = plain.replace(marked, letter)
    if plain[-1:] in "sfrxj" and len(plain) > 1:
        plain = plain[:-1]
    return plain if plain != word and _SYLLABLE.match(plain) else word


def untelex(text: str, keep: frozenset[str] | set[str] = frozenset()) -> str:
    """Undo telex typing slips in lowercase words that are not Vietnamese syllables
    ("ddown" -> "don", "cuwar" -> "cua"). Words with capitals and words in `keep` (the
    shop's own product words, "gas", "nee") stay."""
    return _WORD.sub(lambda m: m[0] if m[0] in keep else _untelex(m[0]), text)


def ingredient_parts(raw: str) -> list[str]:
    """Active ingredients of one drug, in written order: "A + B", "A, B" and "A và B"
    all name the same combination."""
    parts = (normalize_label(part) for part in _INGREDIENT_SEP.split(raw))
    return [part for part in parts if part]
