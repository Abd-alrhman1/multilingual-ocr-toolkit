"""
OCR engine adapters.

Two engines wrapped behind a uniform interface:

  * ``TesseractEngine`` — Google's classic OCR. Fast on Latin script,
    less accurate on Arabic. Requires the ``tesseract`` binary
    installed on the system (apt: ``tesseract-ocr``, brew:
    ``tesseract``, Windows: UB Mannheim build).

  * ``EasyOCREngine`` — JaiNet's neural OCR. Strong on Arabic,
    handles RTL natively, supports many languages in one model.
    Pip-installable (``pip install easyocr``) but downloads ~600 MB
    of weights on first use.

The base ``OCREngine`` class defines the contract. Both engines lazy-
load so importing the package doesn't trigger any heavy work.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TextRegion:
    """A single recognized text region within an image.

    Attributes:
        text: the recognized string.
        bbox: (x_min, y_min, x_max, y_max) in pixels.
        confidence: model confidence in [0, 1]. Some engines return
            None when they don't expose a per-region score.
        script: detected script label (set by the pipeline, not by
            engines themselves).
        engine: name of the engine that produced this region.
    """
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float | None = None
    script: str | None = None
    engine: str | None = None


class OCREngine(ABC):
    """Abstract OCR engine."""

    name: str = "base"

    @abstractmethod
    def recognize(self, image: np.ndarray) -> list[TextRegion]:
        """Run OCR on a numpy image (H, W, 3) BGR or (H, W) gray."""

    def is_available(self) -> bool:
        """Return True if the engine can actually run on this system."""
        try:
            self._ensure_loaded()
            return True
        except Exception as e:
            logger.debug("engine %s not available: %s", self.name, e)
            return False

    def _ensure_loaded(self) -> None:
        """Override to lazy-init heavy resources."""


class TesseractEngine(OCREngine):
    """Wraps pytesseract. Best for Latin script, low resource use.

    By default we run with ``lang="eng"`` because we route Latin-script
    regions here. For multilingual Latin (e.g. French, Spanish) you can
    install additional language packs and pass ``lang="eng+fra+spa"``.
    """

    name = "tesseract"

    def __init__(self, lang: str = "eng", config: str = "--psm 6"):
        self._lang = lang
        self._config = config
        self._pytesseract = None

    def _ensure_loaded(self):
        if self._pytesseract is None:
            import os
            import pytesseract  # noqa: WPS433
            # On Windows, pytesseract often can't find tesseract.exe even
            # when it's installed. Tell it explicitly if the default path exists.
            default_win_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if os.name == "nt" and os.path.exists(default_win_path):
                pytesseract.pytesseract.tesseract_cmd = default_win_path
            # smoke-test that the binary is installed
            pytesseract.get_tesseract_version()
            self._pytesseract = pytesseract

    def recognize(self, image: np.ndarray) -> list[TextRegion]:
        self._ensure_loaded()
        # image_to_data returns per-word boxes + confidence; best for our
        # use because we want regions with positions, not flat text.
        Output = self._pytesseract.Output
        data = self._pytesseract.image_to_data(
            image,
            lang=self._lang,
            config=self._config,
            output_type=Output.DICT,
        )

        regions: list[TextRegion] = []
        n = len(data["text"])
        for i in range(n):
            text = (data["text"][i] or "").strip()
            conf_raw = data["conf"][i]
            try:
                conf = float(conf_raw) / 100.0
            except (TypeError, ValueError):
                conf = None
            if not text or (conf is not None and conf < 0):
                continue
            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])
            regions.append(TextRegion(
                text=text,
                bbox=(x, y, x + w, y + h),
                confidence=conf,
                engine=self.name,
            ))
        return regions


class EasyOCREngine(OCREngine):
    """Wraps EasyOCR. Strong on Arabic + RTL.

    First instantiation downloads model weights (~600 MB, cached after).
    We expose a ``languages`` parameter so the same class serves both
    the Arabic-only path and the multi-script ("mixed") path.
    """

    name = "easyocr"

    def __init__(self, languages: list[str] | None = None, gpu: bool = False):
        # EasyOCR's "ar" model handles Arabic; "en" for Latin English.
        # When pairing Arabic with Latin, pass both as a list — it
        # internally combines them, with one caveat: it cannot pair
        # "ar" with "ch_sim" (Chinese), but "ar" + "en" is supported.
        self._languages = languages or ["ar", "en"]
        self._gpu = gpu
        self._reader = None

    @property
    def languages(self) -> list[str]:
        return list(self._languages)

    def _ensure_loaded(self):
        if self._reader is None:
            import easyocr  # noqa: WPS433
            self._reader = easyocr.Reader(self._languages, gpu=self._gpu)

    def recognize(self, image: np.ndarray) -> list[TextRegion]:
        self._ensure_loaded()
        results = self._reader.readtext(image)
        regions: list[TextRegion] = []
        for bbox, text, conf in results:
            if not text:
                continue
            xs = [int(p[0]) for p in bbox]
            ys = [int(p[1]) for p in bbox]
            regions.append(TextRegion(
                text=text,
                bbox=(min(xs), min(ys), max(xs), max(ys)),
                confidence=float(conf),
                engine=f"{self.name}({'+'.join(self._languages)})",
            ))
        return regions
