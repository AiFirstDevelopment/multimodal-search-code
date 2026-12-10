import numpy as np
from qdrant_client import QdrantClient, models

from mmsearch import store


def make_db():
    client = QdrantClient(":memory:")
    store.create_collection(client)
    vectors = {200: [1.0, 0.0], 201: [0.8, 0.6], 511: [0.0, 1.0]}
    client.upsert(store.COLLECTION, [
        models.PointStruct(id=p, vector={"pooled": (v + [0.0] * 126)}, payload={"page": p})
        for p, v in vectors.items()
    ])
    return client


def test_search_ranks_by_cosine():
    client = make_db()
    hits = store.search_pooled(client, np.array([1.0, 0.0] + [0.0] * 126), top_k=3)
    assert [p for p, _ in hits] == [200, 201, 511]
    assert abs(hits[1][1] - 0.8) < 1e-6


def test_page_range_filter():
    hits = store.search_pooled(make_db(), np.array([1.0] + [0.0] * 127), from_page=201, to_page=600)
    assert [p for p, _ in hits] == [201, 511]


def test_section_from_caption():
    assert store.section_of("Figure 2.2-40. Descent Engine Control Schematic") == "Guidance, Navigation, and Control"
    assert store.section_of("Table 2.10-1. Exterior Lights") == "Lighting"
