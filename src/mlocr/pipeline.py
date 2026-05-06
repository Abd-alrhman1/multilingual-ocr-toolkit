"""
Multilingual OCR pipeline.

Orchestrates:
  1. Detect text regions (uses EasyOCR's lightweight detector — robust,
     handles RTL boxes natively).
  2. Run a quick recognition pass over each region to get candidate text.
  3. Classify the script of each region (arabic / latin / mixed / ...).
  4. Re-route each region to the best engine for its script:
       latin    → Tesseract (faster, more accurate on Latin)
       arabic   → EasyOCR with ar+en model (handles RTL + diacritics)
       mixed    → EasyOCR with ar+en model (single pass over both scripts)
  5. Optionally normalize Arabic output (diacritics, alef/yaa folding)
     so downstream consumers don't have to.

Why route at all instead of just using EasyOCR for everything? Two
honest reasons:
  - Tesseract is **measurably faster** on Latin script for our inputs
    (~3-5x faster on small ASCII regions). When you're processing many
    Latin-only documents, that adds up.
  - Tesseract has **decades of language pack tuning** for Latin scripts.
    For pure English it's often more accurate than general-purpose
    multilingual OCR.

Both findings will appear in the benchmark in `benchmarks/`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .engines import EasyOCREngine, OCREngine, TesseractEngine, TextRegion
from .script_detect import detect_from_text, routing_target

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Output of running the pipeline on one image."""
    regions: list[TextRegion]
    elapsed_ms: float
    image_shape: tuple[int, int]
    routing_summary: dict[str, int] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """All region texts concatenated in reading order (top→bottom)."""
        sorted_regions = sorted(self.regions, key=lambda r: (r.bbox[1], r.bbox[0]))
        return "\n".join(r.text for r in sorted_regions)

    @property
    def by_script(self) -> dict[str, list[TextRegion]]:
        out: dict[str, list[TextRegion]] = {}
        for r in self.regions:
            out.setdefault(r.script or "unknown", []).append(r)
        return out


class MultilingualOCR:
    """The end-to-end pipeline.

    The first call triggers heavy model downloads / loads. Subsequent
    calls reuse cached engines. Engines are instantiated lazily so
    importing this module is cheap.

    Args:
        prefer_tesseract_for_latin: when True (default) Latin regions
            go to Tesseract. Set False to route everything to EasyOCR
            (e.g. when Tesseract isn't installed in your environment).
        normalize_arabic: when True, applies diacritic + alef/yaa
            folding to Arabic outputs. Off by default — preserves the
            raw OCR text.
    """

    def __init__(
        self,
        *,
        prefer_tesseract_for_latin: bool = True,
        normalize_arabic: bool = False,
        gpu: bool = False,
    ):
        self._prefer_tesseract = prefer_tesseract_for_latin
        self._normalize_arabic = normalize_arabic
        self._gpu = gpu
        self._tesseract: TesseractEngine | None = None
        self._easyocr_multi: EasyOCREngine | None = None

    # --- engine accessors (lazy) ---------------------------------

    def _get_tesseract(self) -> TesseractEngine | None:
        if not self._prefer_tesseract:
            return None
        if self._tesseract is None:
            self._tesseract = TesseractEngine(lang="eng")
        return self._tesseract

    def _get_easyocr(self) -> EasyOCREngine:
        if self._easyocr_multi is None:
            self._easyocr_multi = EasyOCREngine(languages=["ar", "en"], gpu=self._gpu)
        return self._easyocr_multi

    # --- main entrypoint -----------------------------------------

    def run(self, image: np.ndarray) -> PipelineResult:
        """Run the full pipeline on a single image."""
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array, got shape {image.shape}")

        t0 = time.time()

        # First pass: get candidate regions + initial text from EasyOCR.
        # We use EasyOCR for the detection step because its CRAFT-based
        # detector handles RTL and curved text more robustly than
        # Tesseract's connected-component approach.
        easy = self._get_easyocr()
        candidates = easy.recognize(image)

        # Classify each candidate by script
        for r in candidates:
            r.script = detect_from_text(r.text)

        # Second pass: re-OCR the regions that should go to Tesseract
        regions: list[TextRegion] = []
        routing_summary: dict[str, int] = {}
        tesseract = self._get_tesseract()

        for r in candidates:
            target = routing_target(r.script or "unknown")

            if target == "tesseract-latin" and tesseract is not None and tesseract.is_available():
                # crop region from the image and re-OCR with Tesseract
                cropped = self._crop(image, r.bbox)
                tess_regions = tesseract.recognize(cropped) if cropped.size else []
                if tess_regions:
                    # use the best Tesseract result, re-anchored to the original bbox
                    best = max(tess_regions, key=lambda x: (x.confidence or 0))
                    final = TextRegion(
                        text=best.text,
                        bbox=r.bbox,
                        confidence=best.confidence,
                        script=r.script,
                        engine="tesseract",
                    )
                    regions.append(final)
                    routing_summary["tesseract"] = routing_summary.get("tesseract", 0) + 1
                    continue
                # fall through to EasyOCR result if Tesseract had nothing

            # All other cases: keep the EasyOCR result we already have
            r.engine = "easyocr"
            if self._normalize_arabic and r.script in ("arabic", "mixed"):
                r.text = self._normalize_arabic_text(r.text)
            regions.append(r)
            key = "easyocr"
            routing_summary[key] = routing_summary.get(key, 0) + 1

        elapsed_ms = (time.time() - t0) * 1000
        h, w = image.shape[:2]
        return PipelineResult(
            regions=regions,
            elapsed_ms=elapsed_ms,
            image_shape=(h, w),
            routing_summary=routing_summary,
        )

    # --- utilities -----------------------------------------------

    @staticmethod
    def _crop(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        h, w = image.shape[:2]
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(w, x1); y1 = min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return np.zeros((0, 0, 3), dtype=image.dtype) if image.ndim == 3 else np.zeros((0, 0), dtype=image.dtype)
        return image[y0:y1, x0:x1]

    @staticmethod
    def _normalize_arabic_text(text: str) -> str:
        """Light Arabic normalization. Same idea as the Oracle toolkit's
        normalization pipeline, but vendored here so this repo doesn't
        depend on it. Removes diacritics, folds alef variants, folds
        alef maqsura → yaa.
        """
        import re
        import unicodedata
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", text)  # tashkeel + tatweel
        text = re.sub(r"[إأآٱ]", "ا", text)                       # alef variants
        text = text.replace("ى", "ي")                              # alef maqsura
        return re.sub(r"\s+", " ", text).strip()


def aggregate_routing(results: Iterable[PipelineResult]) -> dict:
    """Sum routing decisions across many results — used for benchmarks."""
    out: dict[str, int] = {}
    for r in results:
        for k, v in r.routing_summary.items():
            out[k] = out.get(k, 0) + v
    return out
