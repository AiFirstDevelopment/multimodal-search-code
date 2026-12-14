"""The agent's tools for chapter 8 on: search the page images, and read one page."""
import base64
import json
import time

from . import storage, store
from .corpus import ROOT

QUERY_LOG = ROOT / "data" / "queries.jsonl"

SEARCH_TOOL = {
    "name": "search",
    "description": (
        "Search the handbook's page images (and a chart and a slide made from its tables). "
        "The query's words are matched against every part of every page, "
        "so name what would be printed or drawn on the page: labels, part names, numbers. "
        "Returns the 3 best pages, best first, each as 'Page N:' followed by the page image. "
        "Optionally limit the search to a range of pages."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for on the pages"},
            "from_page": {"type": "integer", "description": "Lowest page to search (optional)"},
            "to_page": {"type": "integer", "description": "Highest page to search (optional)"},
        },
        "required": ["query"],
    },
}

READ_PAGE_TOOL = {
    "name": "read_page",
    "description": "Get one page's image by its page number, for example the page after a page that search returned.",
    "input_schema": {
        "type": "object",
        "properties": {"page": {"type": "integer", "description": "The page number"}},
        "required": ["page"],
    },
}


def image_block(key: str) -> dict:
    """An image as a content block Claude can read."""
    data = base64.standard_b64encode(storage.fetch(key)).decode()
    media_type = "image/png" if key.endswith(".png") else "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


class PageTools:
    """The two tools' handlers, sharing the model and the database. `seen` holds every page they returned."""

    def __init__(self, embedder, client, top_k: int = 3, show=print):
        self.embedder, self.client, self.top_k, self.show = embedder, client, top_k, show
        self.seen: set[int] = set()

    def search(self, query: str, from_page: int | None = None, to_page: int | None = None) -> list[dict]:
        start = time.time()
        vectors, _ = self.embedder.embed_query(query)  # one vector per token of the query
        hits = store.search_cells(self.client, vectors, self.top_k, from_page, to_page)
        # Monitoring (chapter 14): one line per search, to watch speed and scores over time.
        QUERY_LOG.parent.mkdir(parents=True, exist_ok=True)
        with QUERY_LOG.open("a") as log:
            log.write(json.dumps({"time": round(start), "query": query, "ms": round((time.time() - start) * 1000),
                                  "pages": [p for p, _ in hits], "scores": [round(s, 2) for _, s in hits]}) + "\n")
        # The scores are printed for us; Claude gets the pages in rank order, without scores.
        self.show("         " + ", ".join(f"page {p} ({score:.2f})" for p, score in hits))
        content = []
        for page, _ in hits:
            self.seen.add(page)
            content.append({"type": "text", "text": f"Page {page}:"})
            content.append(image_block(store.image_key(self.client, page)))
        return content or [{"type": "text", "text": "No pages matched."}]

    def read_page(self, page: int) -> list[dict]:
        # The key from the page's payload, then the image straight from storage; no search.
        self.seen.add(page)
        return [{"type": "text", "text": f"Page {page}:"}, image_block(store.image_key(self.client, page))]

    def handlers(self) -> dict:
        return {"search": self.search, "read_page": self.read_page}
