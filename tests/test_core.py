"""Tests for the script detection + routing + synthetic image plumbing.

These tests deliberately avoid loading real OCR engines (which need
~600 MB of EasyOCR weights and a Tesseract binary). They cover the
logic we own — routing decisions and Unicode classification.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mlocr import (  # noqa: E402
    count_scripts,
    detect_from_text,
    example_set,
    render_text_image,
    routing_target,
)


# --- script counting --------------------------------------------------

def test_count_scripts_pure_latin():
    c = count_scripts("Hello World")
    assert c.latin == 10
    assert c.arabic == 0
    assert c.cjk == 0


def test_count_scripts_pure_arabic():
    c = count_scripts("مرحبا")
    assert c.arabic == 5
    assert c.latin == 0


def test_count_scripts_mixed():
    c = count_scripts("Welcome مرحبا")
    assert c.latin == 7
    assert c.arabic == 5


def test_count_scripts_digits_excluded_from_alpha():
    c = count_scripts("Sale 50%")
    assert c.latin == 4
    assert c.digits == 2  # "50"
    assert c.total_alpha == 4  # only "Sale"


def test_count_scripts_arabic_indic_digits():
    c = count_scripts("سنة ٢٠٢٤")
    assert c.arabic == 3
    assert c.digits == 4


# --- detection -------------------------------------------------------

def test_detect_pure_latin():
    assert detect_from_text("Hello, World!") == "latin"


def test_detect_pure_arabic():
    assert detect_from_text("مرحبا بالعالم") == "arabic"


def test_detect_mixed_balanced():
    assert detect_from_text("Welcome مرحبا") == "mixed"


def test_detect_dominant_arabic_with_one_english_word():
    """Long Arabic + one English word → arabic, not mixed.

    The mixed_threshold default is 20%. One English word in a
    paragraph of Arabic should NOT force re-routing to the multi-
    script engine.
    """
    text = "هذا نص عربي طويل يحتوي على كلمات كثيرة جدا فقط Hello"
    assert detect_from_text(text) == "arabic"


def test_detect_unknown_when_too_few_alpha():
    assert detect_from_text("123 - 456") == "unknown"
    assert detect_from_text("$$ %%") == "unknown"


def test_detect_unknown_for_empty():
    assert detect_from_text("") == "unknown"


# --- routing ---------------------------------------------------------

def test_routing_latin_goes_to_tesseract():
    assert routing_target("latin") == "tesseract-latin"


def test_routing_arabic_goes_to_easyocr_arabic():
    assert routing_target("arabic") == "easyocr-arabic"


def test_routing_mixed_goes_to_easyocr_multi():
    assert routing_target("mixed") == "easyocr-multi"


def test_routing_unknown_falls_back_to_easyocr_multi():
    assert routing_target("unknown") == "easyocr-multi"


def test_routing_cjk_falls_back_to_easyocr_multi():
    """CJK isn't a primary v1 target but should not crash routing."""
    assert routing_target("cjk") == "easyocr-multi"


# --- synthetic images -----------------------------------------------

def test_synthetic_image_has_expected_shape():
    img = render_text_image("Hello", script="latin", width=400, height=120)
    assert img.image.shape == (120, 400, 3)
    assert img.script == "latin"
    assert img.text == "Hello"


def test_example_set_covers_routing_branches():
    images = example_set()
    scripts = {im.script for im in images}
    assert "latin" in scripts
    assert "arabic" in scripts
    assert "mixed" in scripts


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except AssertionError:
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
            failed += 1
        except Exception:
            print(f"ERR  {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(0 if failed == 0 else 1)
