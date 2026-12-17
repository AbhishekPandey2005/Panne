import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image
from pypdf import PdfWriter

from preview import render_page


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        writer = PdfWriter()
        writer.add_blank_page(width=12000, height=6000)
        writer.append(str(Path(__file__).with_name("test_columns.pdf")))
        buffer = BytesIO()
        writer.write(buffer)
        cls.data = buffer.getvalue()

    def test_cited_page_after_blank_page(self):
        with Image.open(BytesIO(render_page(self.data, 2))) as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreater(image.height, image.width)
            self.assertLess(image.convert("L").getextrema()[0], 128)

    def test_large_page_keeps_aspect_ratio(self):
        with Image.open(BytesIO(render_page(self.data, 1))) as image:
            self.assertLessEqual(image.width, 1800)
            self.assertEqual(image.width, 2 * image.height)

    def test_invalid_citation_cannot_wrap_around(self):
        for page in (0, -1, 3):
            with self.assertRaises(ValueError):
                render_page(self.data, page)
