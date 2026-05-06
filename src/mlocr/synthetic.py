"""
Synthetic test image generator.

Produces images of known text on plain backgrounds, useful for:
  * Unit testing the script-detection logic on real-looking inputs.
  * CI smoke tests that don't require downloading OCR weights.
  * The benchmark's "ground truth" set when no curated images are
    available (clearly labeled as synthetic in any results we report).

We deliberately do *not* use this to claim OCR accuracy — only to verify
plumbing and routing. Real benchmarks need real images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Pillow handles RTL via its raqm layout engine when available.
# We import lazily so the package import is cheap.


@dataclass
class SyntheticImage:
    """An image with its ground-truth text and script label."""
    image: np.ndarray
    text: str
    script: str


_FONT_CANDIDATES_LATIN = [
    "DejaVuSans.ttf",
    "Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
]
_FONT_CANDIDATES_ARABIC = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # fallback — DejaVu has Arabic glyphs
    "/usr/share/fonts/truetype/kacst/KacstQurn.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "DejaVuSans.ttf",
]


def _find_font(candidates: list[str], size: int):
    from PIL import ImageFont
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    # Last resort: PIL's built-in bitmap font (no Arabic support)
    return ImageFont.load_default()


def render_text_image(
    text: str,
    *,
    script: str = "latin",
    width: int = 800,
    height: int = 200,
    font_size: int = 36,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    fg_color: tuple[int, int, int] = (0, 0, 0),
) -> SyntheticImage:
    """Render `text` on a plain background and return a SyntheticImage."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    candidates = _FONT_CANDIDATES_ARABIC if script in ("arabic", "mixed") else _FONT_CANDIDATES_LATIN
    font = _find_font(candidates, font_size)

    # Center the text. Pillow's text wrap is awkward for short labels;
    # we just compute size and center it.
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except AttributeError:
        # very old Pillow — best-effort
        tw, th = draw.textsize(text, font=font)
    x = max(10, (width - tw) // 2)
    y = max(10, (height - th) // 2)
    draw.text((x, y), text, font=font, fill=fg_color)
    return SyntheticImage(image=np.array(img), text=text, script=script)


def example_set() -> list[SyntheticImage]:
    """A small fixed set of synthetic images for tests + demos.

    Returns six images covering the routing branches we care about.
    """
    return [
        render_text_image("Hello World", script="latin"),
        render_text_image("Banking Regulations 2025", script="latin"),
        render_text_image("مرحبا بالعالم", script="arabic"),
        render_text_image("النص العربي للاختبار", script="arabic"),
        render_text_image("Welcome مرحبا", script="mixed"),
        render_text_image("Sale تخفيضات 50%", script="mixed"),
    ]
