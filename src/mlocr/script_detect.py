"""
Script detection.

Routes each text region to the right OCR engine based on the dominant
Unicode script. We deliberately work at the *script* level (Arabic vs
Latin vs CJK vs Cyrillic) rather than the *language* level (English vs
French vs Spanish), because:

  1. The OCR engine doesn't care if Latin text is English or French.
     Same characters, same recognition path. Distinguishing them is a
     separate language-ID problem solved AFTER OCR, not before.
  2. Real-world document regions often mix languages within the same
     script (e.g. an English ad with French slogans). Trying to split
     by language inside Latin script just increases error rates.

For routing, four scripts matter for v1:

  * ``arabic``  — Arabic, Persian, Urdu (all use Arabic script)
  * ``latin``   — English, French, Spanish, German, Turkish, etc.
  * ``mixed``   — region contains a meaningful share of both
  * ``unknown`` — region has too few classifiable characters

How detection works
-------------------
Two paths:

  1. ``detect_from_text(s)`` — classify a string by counting Unicode
     code points per script. Used after a candidate transcription, or
     when text is already extracted.

  2. ``detect_from_image(image_region)`` — for a raw image region, we
     do a quick low-cost OCR pass (EasyOCR's detector + a small
     recognizer) to get candidate text, then run path 1. This is the
     production path and runs lazily.

Path 2 lives in ``ocr.py`` (it needs the OCR engines). This file owns
the script logic itself — pure-text classification with no ML deps.
"""

from __future__ import annotations

from dataclasses import dataclass


# Unicode script ranges we care about for v1.
# Source: Unicode Standard 15.0, simplified for OCR use.
_SCRIPT_RANGES = {
    "arabic": [
        (0x0600, 0x06FF),  # Arabic
        (0x0750, 0x077F),  # Arabic Supplement
        (0x08A0, 0x08FF),  # Arabic Extended-A
        (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
        (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
    ],
    "latin": [
        (0x0041, 0x005A),  # A-Z
        (0x0061, 0x007A),  # a-z
        (0x00C0, 0x024F),  # Latin-1 Supplement + Extended-A/B
        (0x1E00, 0x1EFF),  # Latin Extended Additional
    ],
    # Future scripts (not routed yet, but classified for visibility):
    "cjk": [
        (0x4E00, 0x9FFF),  # CJK Unified Ideographs
        (0x3040, 0x309F),  # Hiragana
        (0x30A0, 0x30FF),  # Katakana
        (0xAC00, 0xD7AF),  # Hangul Syllables
    ],
    "cyrillic": [
        (0x0400, 0x04FF),
        (0x0500, 0x052F),
    ],
}


@dataclass
class ScriptCounts:
    """Per-script Unicode code point counts for a string."""
    arabic: int = 0
    latin: int = 0
    cjk: int = 0
    cyrillic: int = 0
    digits: int = 0
    other: int = 0

    @property
    def total_alpha(self) -> int:
        """Total characters in any classifiable script (excludes digits/punct)."""
        return self.arabic + self.latin + self.cjk + self.cyrillic


def _char_in_ranges(cp: int, ranges) -> bool:
    return any(lo <= cp <= hi for lo, hi in ranges)


def count_scripts(text: str) -> ScriptCounts:
    """Count code points per script category in `text`."""
    counts = ScriptCounts()
    for ch in text:
        cp = ord(ch)
        if 0x0030 <= cp <= 0x0039 or 0x0660 <= cp <= 0x0669 or 0x06F0 <= cp <= 0x06F9:
            counts.digits += 1
            continue
        matched = False
        for script, ranges in _SCRIPT_RANGES.items():
            if _char_in_ranges(cp, ranges):
                setattr(counts, script, getattr(counts, script) + 1)
                matched = True
                break
        if not matched and ch.strip():
            counts.other += 1
    return counts


def detect_from_text(
    text: str,
    *,
    mixed_threshold: float = 0.20,
    min_alpha: int = 3,
) -> str:
    """Return the script label for a string.

    Args:
        text: input string.
        mixed_threshold: if both Arabic and Latin shares are at least
            this fraction of total alpha characters, return "mixed".
            Default 0.20 catches the cases that matter in MENA
            advertising (Arabic body + English brand, or vice versa)
            without being so sensitive that a single English word in
            an Arabic paragraph forces a re-route.
        min_alpha: if total classifiable alpha characters fall below
            this, return "unknown" — the region is mostly digits,
            punctuation, or noise.

    Returns:
        One of: ``"arabic"``, ``"latin"``, ``"mixed"``, ``"cjk"``,
        ``"cyrillic"``, ``"unknown"``.
    """
    counts = count_scripts(text)
    if counts.total_alpha < min_alpha:
        return "unknown"

    # Identify the top-2 scripts among the routable ones (arabic/latin)
    # plus the others for visibility.
    scores = {
        "arabic": counts.arabic,
        "latin": counts.latin,
        "cjk": counts.cjk,
        "cyrillic": counts.cyrillic,
    }
    total = counts.total_alpha
    arabic_share = counts.arabic / total
    latin_share = counts.latin / total

    if arabic_share >= mixed_threshold and latin_share >= mixed_threshold:
        return "mixed"

    return max(scores, key=scores.get)


def routing_target(script: str) -> str:
    """Map a script label to the OCR engine to use.

    For v1 we route as follows:
      * arabic  → easyocr-arabic
      * latin   → tesseract-latin (faster, more accurate on Latin)
      * mixed   → easyocr-multi (single pass, both scripts at once)
      * other   → easyocr-multi (best-effort fallback)
    """
    table = {
        "arabic": "easyocr-arabic",
        "latin": "tesseract-latin",
        "mixed": "easyocr-multi",
    }
    return table.get(script, "easyocr-multi")
