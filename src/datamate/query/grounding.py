"""Check that what the parser chose is written in the question.

A small model given a shop's filter values tends to use them even when the question never
names them (a customer segment on a plain revenue question, a nearby category for an
active ingredient). Every filter value, the year-based periods, and the shift must be
traceable to the question's own words, compared without diacritics.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

_TOKEN = re.compile(r"[a-z0-9]+")

# Vietnamese wording for the coded values shops store. Keys and phrases are already
# accent-stripped token strings; a value also matches when all of its own tokens appear.
_ALIASES: dict[str, tuple[str, ...]] = {
    "cash": ("tien mat", "tm"),
    "tien mat": ("cash", "tm"),
    "transfer": ("chuyen khoan", "ck", "ngan hang"),
    "chuyen khoan": ("ck", "transfer", "ngan hang"),
    "ewallet": ("vi dien tu", "vi dt", "momo", "zalopay", "zalo pay", "vnpay", "shopeepay"),
    "vi dien tu": ("ewallet", "vi dt", "momo", "zalopay", "zalo pay", "vnpay", "shopeepay"),
    "cod": ("thu ho",),
    "thu ho cod": ("cod", "thu ho"),
    "debt": ("ghi no", "cong no", "ghi so", "mua chiu"),
    "ghi no": ("debt", "cong no", "ghi so", "mua chiu"),
    "store": ("tai quay", "tai cua hang", "tai tiem", "tai quan", "tai cho", "offline"),
    "zalo oa": ("zalo",),
    "phone": ("dien thoai", "goi dien", "hotline"),
    "le": ("khach le",),
    "than thiet": ("khach quen", "thanh vien"),
    "si": ("khach si", "ban buon", "dai ly"),
}
_SHIFT_WORDS = {"morning": "sang", "afternoon": "chieu"}
# Words that show the question is about that kind of filter. A value the question does not
# mention, in a question without these words, is a stray guess and is dropped; otherwise
# the question may hold a condition the shop's values cannot express.
_CUES: dict[str, tuple[str, ...]] = {
    "customer_segment": ("khach",),
    "payment_method": ("tra", "thanh toan", "vi"),
    "channel": ("kenh", "qua", "tai", "online", "offline"),
    "category": ("nhom", "loai", "thuoc", "mon", "dong", "hang", "nganh"),
    "product": ("mat hang", "san pham", "mon", "nhom", "loai", "thuoc"),
}
PRODUCT_CUES = _CUES["product"]
_GENERIC = frozenset({"ca", "khach", "nhom", "hang", "loai", "thu", "le"})
_YEAR_WORDS = ("nam", "yoy")
_JAN_FIRST = re.compile(r"(?<!\d)0?1/0?1(?![\d/])")
# "đơn từ 130.000 đồng trở lên", "khách mua ít nhất 5 đơn", "nợ trên 15 ngày": a threshold
# on an order, customer or day. No metric filter expresses one.
_THRESHOLD = re.compile(
    r"\b(?:tro len|tro xuong)\b|\b(?:it nhat|toi thieu|toi da|tren|duoi|vuot qua|vuot) \d"
)
_THRESHOLD_SIGN = re.compile(r"(?:[≥≤]|[<>]=?)\s*\d")
# Product attributes the rulebook defines from a drug catalog (§6). Until the catalog is
# loaded and has metrics, a question filtering on them is out of scope.
_UNSUPPORTED_ATTRIBUTES = ("hoat chat", "ke don")


def fold(text: str) -> str:
    """Lowercase, no diacritics, đ as d, punctuation as spaces, single-spaced."""
    nfd = unicodedata.normalize("NFD", text.casefold())
    bare = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d")
    return " ".join(_TOKEN.findall(bare))


def _marked_words(text: str) -> list[str]:
    """Lowercase words with their diacritics kept."""
    return re.findall(r"\w+", unicodedata.normalize("NFC", text.casefold()))


def _is_initialism(word: str) -> bool:
    """An upper-case short form of four or five letters ("TMĐT"); three-letter codes
    such as COD are too easy to spell by chance."""
    return 4 <= len(word) <= 5 and word.isalpha() and word.isupper()


def _same_word(written: str, wanted: str) -> bool:
    """Exact, or one stray trailing letter on a longer word ("thoaij", "mooix")."""
    return written == wanted or (
        len(wanted) >= 3 and len(written) == len(wanted) + 1 and written.startswith(wanted)
    )


class QuestionText:
    def __init__(
        self, question: str, same_product: Callable[[str], bool] | None = None
    ) -> None:
        self.raw = question
        # Asked about a product that shares some but not all words with the question.
        self._same_product = same_product
        self.folded = fold(question)
        self.words = self.folded.split()
        self.tokens = frozenset(self.words)
        self._marked = _marked_words(question)

    def has_word(self, wanted: str) -> bool:
        return any(_same_word(word, wanted) for word in self.words)

    def has_phrase(self, phrase: str) -> bool:
        wanted = phrase.split()
        size = len(wanted)
        return any(
            all(_same_word(self.words[i + j], wanted[j]) for j in range(size))
            for i in range(len(self.words) - size + 1)
        )

    def mentions_value(self, value: str) -> bool:
        folded = fold(value)
        if not folded:
            return False
        if all(self.has_word(word) for word in folded.split()):
            return True
        if any(self.has_phrase(alias) for alias in _ALIASES.get(folded, ())):
            return True
        # "Sàn TMĐT": an upper-case short form matches the words it stands for.
        words = re.findall(r"\w+", unicodedata.normalize("NFC", value))
        return bool(words) and any(_is_initialism(word) for word in words) and all(
            self.has_word(fold(word)) or (_is_initialism(word) and self.has_initials(fold(word)))
            for word in words
            if fold(word)
        )

    def has_initials(self, letters: str) -> bool:
        """Consecutive question words whose first letters spell `letters`."""
        size = len(letters)
        return any(
            "".join(word[0] for word in self.words[i : i + size]) == letters
            for i in range(len(self.words) - size + 1)
        )

    def product_word_hits(self, name: str) -> tuple[int, int]:
        """(words of the name found in the question, words that count).

        Pack sizes (330ml, 20) and one-letter size marks ((M), (L)) do not count. A word
        typed with diacritics must keep them: "đầu" in the question is not "dâu" in the
        name, while an unaccented "dau" may be either.
        """
        words = [
            word
            for word in _marked_words(name)
            if len(word) >= 2 and not any(ch.isdigit() for ch in word)
        ]
        hits = sum(1 for word in words if self._has_marked_word(word))
        return hits, len(words)

    def mentions_product(self, name: str) -> bool:
        hits, total = self.product_word_hits(name)
        if total > 0 and hits == total:
            return True
        return hits > 0 and self._same_product is not None and self._same_product(name)

    def _has_marked_word(self, wanted: str) -> bool:
        bare = fold(wanted)
        for word in self._marked:
            if not _same_word(fold(word), bare):
                continue
            if fold(word) == word or word.startswith(wanted):
                return True
        return False

    def is_stray(self, field: str, value: str) -> bool:
        """An unmentioned value that shares no specific word with the question, which has
        no word pointing at this kind of filter either."""
        specific = [word for word in fold(value).split() if word not in _GENERIC]
        if any(self.has_word(word) for word in specific):
            return False
        return not any(self.has_phrase(cue) for cue in _CUES.get(field, ()))

    def mentions_shift(self, shift: str) -> bool:
        word = _SHIFT_WORDS.get(shift)
        return word is not None and self.has_word(word)

    def mentions_year(self) -> bool:
        """năm / yoy: a same-period-last-year baseline or a year-to-date period."""
        return any(word in self.tokens for word in _YEAR_WORDS)

    def mentions_jan_first(self) -> bool:
        return bool(_JAN_FIRST.search(self.raw))

    def has_threshold(self) -> bool:
        return bool(_THRESHOLD.search(self.folded) or _THRESHOLD_SIGN.search(self.raw))

    def has_unsupported_attribute(self) -> bool:
        return any(self.has_phrase(phrase) for phrase in _UNSUPPORTED_ATTRIBUTES)


def filter_inside_term(question: str, value: str, term_names: list[str]) -> str | None:
    """The rulebook term that holds a filter value in this question, or None.

    "tiền thu máy cũ của khách": the words "máy cũ" belong to the rulebook term "Thu máy
    cũ" (trade-in money), so "máy cũ" there is not the product group. A term matches when
    its words appear in order with at most one other word between them.
    """
    words = fold(question).split()
    wanted = fold(value)
    if not wanted:
        return None
    for name in term_names:
        term = fold(name).split()
        if len(term) < 2 or f" {wanted} " not in f" {' '.join(term)} ":
            continue
        if any(_in_order(words, start, term) for start in range(len(words))):
            return name
    return None


def _in_order(words: list[str], start: int, term: list[str], max_skipped: int = 1) -> bool:
    """`term` begins at `start` and its words follow in order, skipping at most one word."""
    if words[start] != term[0]:
        return False
    pos, skipped = start, 0
    for part in term[1:]:
        nxt = pos + 1
        while nxt < len(words) and words[nxt] != part and skipped < max_skipped:
            nxt += 1
            skipped += 1
        if nxt >= len(words) or words[nxt] != part:
            return False
        pos = nxt
    return True
