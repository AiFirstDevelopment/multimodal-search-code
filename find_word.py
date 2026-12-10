"""Chapter 2: which pages' OCR text contains a word?

uv run find_word.py K7
"""
import sys

from mmsearch.corpus import ocr_text

word = sys.argv[1]
pages = ocr_text()
found = [page for page, text in pages.items() if word.lower() in text.lower()]
print(f'"{word}" appears in the OCR text of {len(found)} of {len(pages)} pages: {", ".join(found) or "none"}')
