"""Local, single-page PDF previews."""

from contextlib import closing
from io import BytesIO
from threading import Lock

import pypdfium2 as pdfium


# PDFium requires serialized access even for different Streamlit sessions.
_PDFIUM_LOCK = Lock()


def render_page(data: bytes, page_number: int) -> bytes:
    """Render a one-based PDF page as a PNG, bounding the longest side."""
    try:
        with _PDFIUM_LOCK, pdfium.PdfDocument(data) as document:
            if not 1 <= page_number <= len(document):
                raise ValueError("Page number outside the PDF.")
            with closing(document[page_number - 1]) as page:
                width, height = page.get_size()
                if width <= 0 or height <= 0:
                    raise ValueError("Invalid PDF page dimensions.")
                scale = min(3, 1800 / max(width, height))
                with closing(page.render(scale=scale)) as bitmap, bitmap.to_pil() as image:
                    output = BytesIO()
                    image.save(output, format="PNG")
                    return output.getvalue()
    except (pdfium.PdfiumError, OSError, OverflowError) as exc:
        raise ValueError("Could not render this PDF page.") from exc
