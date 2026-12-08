"""Per-language expected-script filter, applied before reservoir sampling.

A sentence is off-script for its language if it contains a *letter* whose
Unicode character name doesn't match any of that language's expected script
keywords (e.g. a Latin letter inside an `ara` sentence that should be
Arabic-script). Digits, punctuation, whitespace, and combining marks are
script-agnostic and never trigger a mismatch -- only letters do, since
those are what carry a sentence's actual script identity.

Digraphic languages (`srp`, `tat`, see docs/METHODOLOGY.md) are given the
union of both scripts they're genuinely attested in, so this filter doesn't
fight the project's own documented treatment of them.
"""

from __future__ import annotations

import unicodedata


def char_matches_script(ch: str, keywords: tuple[str, ...]) -> bool:
    """True if `ch` is not a letter, or its Unicode name contains one of
    `keywords` (e.g. "CYRILLIC", "CJK", "ARABIC")."""
    if not ch.isalpha():
        return True
    name = unicodedata.name(ch, "")
    return any(keyword in name for keyword in keywords)


def sentence_matches_script(text: str, keywords: tuple[str, ...]) -> bool:
    """True if every letter in `text` matches one of `keywords`."""
    return all(char_matches_script(ch, keywords) for ch in text)
