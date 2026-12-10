"""One tool for chapters 1 and 2: keyword search over the pages' text."""
from . import keyword

SEARCH_TOOL = {
    "name": "search",
    "description": (
        "Keyword search over the handbook's pages. Returns up to 3 pages, best first. "
        "Each result starts with a line like [p196], then the page's text."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Words to search for"}},
        "required": ["query"],
    },
}


def make_search(docs: dict[str, str]):
    """Return the function that runs the search tool over these documents."""
    def search(query: str) -> str:
        hits = keyword.search(docs, query)
        if not hits:
            return "No pages matched."
        return "\n\n".join(f"[p{doc_id}]\n{docs[doc_id]}" for doc_id, _ in hits)
    return search
