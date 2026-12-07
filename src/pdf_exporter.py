import os
import re
from fpdf import FPDF


def _find_unicode_font() -> str | None:
    """Windows ve Linux (Streamlit Cloud) sistemlerinde Türkçe destekli font arar."""
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _clean_markdown(text: str) -> str:
    """PDF içinde çirkin duran temel Markdown işaretlerini temizler."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    return text


def create_pdf_bytes(title: str, content: str) -> bytes:
    """Verilen başlık ve metinden indirilebilir PDF byte verisi üretir."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    font_path = _find_unicode_font()
    if font_path:
        pdf.add_font("CustomFont", "", font_path)
        font_family = "CustomFont"
    else:
        font_family = "Helvetica"

    pdf.set_font(font_family, size=14)
    pdf.multi_cell(0, 10, _clean_markdown(title))
    pdf.ln(4)

    pdf.set_font(font_family, size=11)
    pdf.multi_cell(0, 7, _clean_markdown(content))

    return bytes(pdf.output())