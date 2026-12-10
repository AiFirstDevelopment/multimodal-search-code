"""The handbook pages: their catalogue and their OCR text."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus" / "apollo-lm"


def catalogue() -> list[dict]:
    """Each image's id (n), kind, caption and image path: the 40 handbook pages, then (chapter 12) a chart and a
    slide made from the handbook's tables."""
    return json.loads((CORPUS / "pages.json").read_text()) + json.loads((CORPUS / "other" / "images.json").read_text())


def ocr_text(kinds: tuple[str, ...] = ("text", "table", "diagram")) -> dict[str, str]:
    """The Internet Archive's OCR of each page, keyed by page id, for the pages of the given kinds."""
    ocr = json.loads((CORPUS / "ocr.json").read_text())
    return {str(p["n"]): ocr[str(p["n"])] for p in catalogue() if p["kind"] in kinds}


def reading_text() -> dict[str, str]:
    """What a vision model (Claude Opus) read on each page: its text, tables and a description of each diagram.
    The other road, reading pages into text, kept here only to compare against in chapter 13."""
    pages = json.loads((CORPUS / "readings.json").read_text())["pages"]
    out = {}
    for n, page in pages.items():
        r = page["reading"]
        diagrams = [d if isinstance(d, str) else json.dumps(d) for d in r.get("diagrams", [])]
        out[n] = "\n".join([r.get("text", "")] + r.get("tables", []) + diagrams)
    return out
