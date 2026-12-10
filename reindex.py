"""Chapter 14: re-embed only the images that changed, were added or were removed.

uv run reindex.py
"""
from qdrant_client import models

from mmsearch import store
from mmsearch.corpus import catalogue
from mmsearch.model import MODEL_ID, Embedder
from mmsearch.pages import load_image

client = store.open_db()
stored, _ = client.scroll(store.COLLECTION, limit=10_000, with_payload=True)
stored = {p.id: p.payload for p in stored}
entries = {e["n"]: e for e in catalogue()}

# Images whose fingerprint or model differs from what is stored, or that are new.
changed = [n for n, e in entries.items()
           if n not in stored
           or stored[n]["image_sha256"] != store.image_hash(e["image"])
           or stored[n]["model"] != MODEL_ID]
removed = [n for n in stored if n not in entries]
print(f"{len(entries)} images in the catalogue, {len(stored)} in the database: "
      f"{len(changed)} to embed, {len(removed)} to delete")

if removed:
    client.delete(store.COLLECTION, points_selector=models.PointIdsList(points=removed))
if changed:
    embedder = Embedder()
    for n in changed:
        pv = embedder.embed_pages([load_image(n)])[0]
        client.upsert(store.COLLECTION, [store.point(entries[n], pv)])
        print(f"  embedded {n}")
print("done")
