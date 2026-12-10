"""The vector database: Qdrant, running inside Python (local mode), no server needed."""
import re

from qdrant_client import QdrantClient, models

from .corpus import ROOT

COLLECTION = "pages"
DOCUMENT = "Apollo Operations Handbook, Lunar Module, Volume I"
# The handbook's sections, by the number at the start of a figure or table caption.
SECTIONS = {
    "2.2": "Guidance, Navigation, and Control", "2.3": "Main Propulsion", "2.4": "Reaction Control",
    "2.5": "Electrical Power", "2.6": "Environmental Control", "2.7": "Communications",
    "2.8": "Explosive Devices", "2.10": "Lighting",
}


def open_db() -> QdrantClient:
    """A Qdrant database kept in the folder data/qdrant."""
    return QdrantClient(path=str(ROOT / "data" / "qdrant"))


def create_collection(client: QdrantClient):
    """One point per page, with three named vectors:
    "pooled":      the page's average vector (one vector);
    "cells":       every vector the model made for the page (many vectors), scored by MaxSim;
    "cells_small": the cells averaged 2 x 2 (a quarter as many vectors), scored by MaxSim (chapter 11).
    """
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={
            "pooled": models.VectorParams(size=128, distance=models.Distance.COSINE),
            "cells": models.VectorParams(
                size=128, distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
                hnsw_config=models.HnswConfigDiff(m=0),  # no search index: only "pooled" is indexed
            ),
            "cells_small": models.VectorParams(
                size=128, distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
                hnsw_config=models.HnswConfigDiff(m=0),  # no search index: only "pooled" is indexed
            ),
        },
    )
    # An index on the page number makes filtered search fast on a Qdrant server. Local mode filters without it.
    client.create_payload_index(COLLECTION, "page", models.PayloadSchemaType.INTEGER)


def section_of(caption: str) -> str:
    """The handbook section a page belongs to, from its caption's figure or table number."""
    m = re.search(r"(?:Figure|Table) (\d+\.\d+)", caption)
    return SECTIONS.get(m.group(1), "") if m else ""


def payload(entry: dict, rows: int, cols: int, first_cell: int) -> dict:
    """What is stored next to a page's vectors (Qdrant calls it the payload)."""
    return {
        "page": entry["n"],
        "image_key": entry["image"],  # where the image is kept in storage
        "kind": entry["kind"],        # diagram, table, text; chart or slide (chapter 12)
        "document": entry.get("document", DOCUMENT),
        "section": section_of(entry["caption"]),
        "grid": [rows, cols],          # the page's cells: rows x cols
        "first_cell": first_cell,      # vectors first_cell ... first_cell + rows*cols - 1 are the cells, row by row
    }


def page_filter(from_page: int | None, to_page: int | None):
    """A Qdrant filter for a range of pages, or None for every page."""
    if from_page is None and to_page is None:
        return None
    return models.Filter(must=[models.FieldCondition(key="page", range=models.Range(gte=from_page, lte=to_page))])


def search_pooled(client: QdrantClient, vector, top_k=5, from_page=None, to_page=None):
    """Pages whose average vector is closest to the query vector (cosine), best first."""
    res = client.query_points(
        COLLECTION, query=list(map(float, vector)), using="pooled", limit=top_k,
        query_filter=page_filter(from_page, to_page), with_payload=True,
    )
    return [(p.payload["page"], p.score) for p in res.points]


def search_cells(client: QdrantClient, vectors, top_k=5, from_page=None, to_page=None, using="cells"):
    """Pages scored by MaxSim between the query's vectors and the page's vectors, best first."""
    res = client.query_points(
        COLLECTION, query=[list(map(float, v)) for v in vectors], using=using, limit=top_k,
        query_filter=page_filter(from_page, to_page), with_payload=True,
    )
    return [(p.payload["page"], p.score) for p in res.points]


def search_two_pass(client: QdrantClient, vectors, mean, top_k=5, first_pass=10):
    """A cheap first pass (one vector per page, cosine) keeps `first_pass` pages;
    an exact second pass (MaxSim over every vector) ranks only those."""
    res = client.query_points(
        COLLECTION,
        prefetch=models.Prefetch(query=list(map(float, mean)), using="pooled", limit=first_pass),
        query=[list(map(float, v)) for v in vectors], using="cells", limit=top_k, with_payload=True,
    )
    return [(p.payload["page"], p.score) for p in res.points]
