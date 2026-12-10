"""Keyword search: score each document by how often it contains the query's words."""
import re

# Words too common to tell documents apart.
STOP = set("a an and are as at be by for from how in is it of on or that the this to what when where which who why with".split())


def words(text: str) -> list[str]:
    """Lower-case words and numbers, without stop words."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def search(docs: dict[str, str], query: str, top_k: int = 3) -> list[tuple[str, int]]:
    """Return (document id, score) for the documents that contain query words, best first.

    The score is the number of times the query's words appear in the document.
    """
    terms = set(words(query))
    scored = []
    for doc_id, text in docs.items():
        score = sum(1 for w in words(text) if w in terms)
        if score > 0:
            scored.append((doc_id, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]
