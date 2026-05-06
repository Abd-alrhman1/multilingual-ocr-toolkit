"""
Streamlit demo for the multilingual OCR toolkit.

Run with:
    streamlit run scripts/streamlit_app.py

What you see:
  - Upload an image (PNG / JPG)
  - The toolkit detects text regions, classifies each by script,
    routes to the right OCR engine
  - Bounding boxes drawn on the image, color-coded by script
  - Extracted text with script tags + per-region confidence

First run downloads ~600 MB of EasyOCR weights — patience.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mlocr import MultilingualOCR, example_set  # noqa: E402

# Color per script for the bounding-box overlay
SCRIPT_COLORS = {
    "latin": (66, 133, 244),     # blue
    "arabic": (15, 157, 88),     # green
    "mixed": (251, 188, 5),      # yellow
    "unknown": (180, 180, 180),  # gray
    "cjk": (219, 68, 55),        # red
    "cyrillic": (171, 71, 188),  # purple
}


@st.cache_resource(show_spinner="Loading OCR engines (one-time, ~600MB on first run)...")
def get_pipeline(prefer_tesseract: bool, normalize_arabic: bool):
    return MultilingualOCR(
        prefer_tesseract_for_latin=prefer_tesseract,
        normalize_arabic=normalize_arabic,
    )


def draw_overlay(image: np.ndarray, regions) -> Image.Image:
    """Draw bounding boxes color-coded by script."""
    img = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for r in regions:
        color = SCRIPT_COLORS.get(r.script or "unknown", (128, 128, 128))
        x0, y0, x1, y1 = r.bbox
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        # Tag in top-left corner of the bbox
        label = (r.script or "?")[:3]
        draw.text((x0 + 4, y0 + 2), label, fill=color, font=font)
    return img


# --- UI ---------------------------------------------------------------

st.set_page_config(page_title="Multilingual OCR Toolkit", layout="wide")
st.title("📄 Multilingual OCR Toolkit")
st.caption(
    "Detects script per text region (Arabic vs Latin) and routes each "
    "region to the right OCR engine. Built for MENA documents that "
    "freely mix English and Arabic — packaging, ads, signage, forms."
)

with st.sidebar:
    st.header("Settings")
    prefer_tesseract = st.checkbox(
        "Use Tesseract for Latin regions",
        value=True,
        help="Tesseract is faster and often more accurate on Latin text. "
             "Uncheck to route everything to EasyOCR.",
    )
    normalize_arabic = st.checkbox(
        "Normalize Arabic output",
        value=False,
        help="Strip diacritics, fold alef variants. Useful for downstream "
             "search; turn off if you need raw OCR text.",
    )
    st.markdown("---")
    st.markdown("**Source:** [github.com/Abd-alrhman1/multilingual-ocr-toolkit]"
                "(https://github.com/Abd-alrhman1/multilingual-ocr-toolkit)")

pipeline = get_pipeline(prefer_tesseract, normalize_arabic)

# Image input
st.subheader("Input")
col_upload, col_demo = st.columns([2, 1])
uploaded = col_upload.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
demo_choice = col_demo.selectbox(
    "or pick a built-in synthetic example",
    ["—"] + [f"example {i+1}" for i in range(6)],
)

# Load the chosen image
image_array: np.ndarray | None = None
caption: str | None = None
if uploaded is not None:
    image_array = np.array(Image.open(uploaded).convert("RGB"))
    caption = f"Uploaded: {uploaded.name}"
elif demo_choice != "—":
    idx = int(demo_choice.split()[-1]) - 1
    sample = example_set()[idx]
    image_array = sample.image
    caption = f"Synthetic — script: {sample.script}, text: {sample.text!r}"

if image_array is None:
    st.info("Upload an image or pick a built-in example to start.")
    st.stop()

st.subheader("Result")
col_in, col_out = st.columns(2)
col_in.image(image_array, caption=caption, use_column_width=True)

with st.spinner("Running OCR..."):
    result = pipeline.run(image_array)

overlay = draw_overlay(image_array, result.regions)
col_out.image(overlay, caption=f"{len(result.regions)} regions · "
                                f"{result.elapsed_ms:.0f} ms",
              use_column_width=True)

# Region table
st.subheader("Extracted text")
if not result.regions:
    st.warning("No text regions detected.")
else:
    rows = []
    for i, r in enumerate(result.regions, 1):
        rows.append({
            "#": i,
            "Script": r.script,
            "Engine": r.engine,
            "Confidence": f"{r.confidence:.2f}" if r.confidence is not None else "—",
            "Text": r.text,
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

# Routing breakdown
st.subheader("Routing summary")
cols = st.columns(len(result.routing_summary) or 1)
for col, (engine, count) in zip(cols, sorted(result.routing_summary.items())):
    col.metric(engine, count)
