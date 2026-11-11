"""Similarity-based few-shot selection for the extension parser."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from datamate.query.grounding import fold


def _filtered_words(text: str, mask_words: frozenset[str]) -> list[str]:
    return [word for word in fold(text).split() if len(word) >= 2 and word not in mask_words]


def _char_trigrams(words: list[str]) -> frozenset[str]:
    clean = " ".join(words)
    if len(clean) < 3:
        return frozenset()
    return frozenset(clean[i : i + 3] for i in range(len(clean) - 2))


def rank_examples(
    question: str,
    example_questions: Sequence[str],
    mask: Iterable[str] = (),
) -> list[int]:
    """Return indices of example_questions ordered most similar to `question` first.

    Ties break by the lower index. Deterministic, pure Python, no network.
    """
    n_examples = len(example_questions)
    if n_examples == 0:
        return []

    mask_words = frozenset(
        word for item in mask for word in fold(item).split() if len(word) >= 2
    )

    q_words_list = _filtered_words(question, mask_words)
    q_words = frozenset(q_words_list)
    q_trigrams = _char_trigrams(q_words_list)

    ex_words_lists = [_filtered_words(ex_q, mask_words) for ex_q in example_questions]
    ex_word_sets = [frozenset(words) for words in ex_words_lists]
    ex_trigram_sets = [_char_trigrams(words) for words in ex_words_lists]

    df: dict[str, int] = {}
    for word_set in ex_word_sets:
        for word in word_set:
            df[word] = df.get(word, 0) + 1

    default_idf = math.log(n_examples + 1) + 1.0
    idf: dict[str, float] = {
        word: math.log((n_examples + 1) / (count + 1)) + 1.0 for word, count in df.items()
    }

    def weight(word: str) -> float:
        return idf.get(word, default_idf)

    scored: list[tuple[float, int]] = []
    for idx in range(n_examples):
        ex_words = ex_word_sets[idx]
        union_words = q_words | ex_words
        if union_words:
            shared_words = q_words & ex_words
            word_score = sum(weight(w) for w in shared_words) / sum(
                weight(w) for w in union_words
            )
        else:
            word_score = 0.0

        ex_trigrams = ex_trigram_sets[idx]
        union_trigrams = q_trigrams | ex_trigrams
        if union_trigrams:
            trigram_jaccard = len(q_trigrams & ex_trigrams) / len(union_trigrams)
        else:
            trigram_jaccard = 0.0

        score = word_score + 0.5 * trigram_jaccard
        scored.append((-score, idx))

    scored.sort()
    return [idx for _neg_score, idx in scored]
