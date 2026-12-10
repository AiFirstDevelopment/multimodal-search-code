"""The handbook pages: their catalogue and their OCR text."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus" / "apollo-lm"


def catalogue() -> list[dict]:
    """Each page's id (n), kind, caption and image path."""
    return json.loads((CORPUS / "pages.json").read_text())


def ocr_text(kinds: tuple[str, ...] = ("text", "table", "diagram")) -> dict[str, str]:
    """The Internet Archive's OCR of each page, keyed by page id, for the pages of the given kinds."""
    ocr = json.loads((CORPUS / "ocr.json").read_text())
    return {str(p["n"]): ocr[str(p["n"])] for p in catalogue() if p["kind"] in kinds}
