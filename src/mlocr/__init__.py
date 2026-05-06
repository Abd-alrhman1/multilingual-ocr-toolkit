"""mlocr — production-aware multilingual OCR toolkit (Arabic + Latin)."""

from .engines import EasyOCREngine, OCREngine, TesseractEngine, TextRegion
from .pipeline import MultilingualOCR, PipelineResult, aggregate_routing
from .script_detect import (
    ScriptCounts,
    count_scripts,
    detect_from_text,
    routing_target,
)
from .synthetic import SyntheticImage, example_set, render_text_image

__version__ = "0.1.0"

__all__ = [
    "EasyOCREngine",
    "MultilingualOCR",
    "OCREngine",
    "PipelineResult",
    "ScriptCounts",
    "SyntheticImage",
    "TesseractEngine",
    "TextRegion",
    "aggregate_routing",
    "count_scripts",
    "detect_from_text",
    "example_set",
    "render_text_image",
    "routing_target",
]
