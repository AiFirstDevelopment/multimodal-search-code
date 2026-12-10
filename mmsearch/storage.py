"""Where the page images are kept. Here a folder; in production an object store such as S3 or R2,
read by the same key."""
from .corpus import CORPUS, catalogue


def key_for(page: int) -> str:
    """The storage key of a page's image, from the catalogue."""
    return next(e["image"] for e in catalogue() if e["n"] == page)


def fetch(key: str) -> bytes:
    """The image stored under this key."""
    return (CORPUS / key).read_bytes()
