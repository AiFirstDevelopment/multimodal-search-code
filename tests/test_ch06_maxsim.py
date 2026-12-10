import numpy as np
from qdrant_client import QdrantClient, models

from mmsearch import store
from mmsearch.vectors import maxsim


def unit(*xs):
    v = np.array(xs + (0.0,) * (128 - len(xs)))
    return v / np.linalg.norm(v)


def test_maxsim_by_hand():
    query = np.array([unit(1, 0), unit(0, 1)])
    page = np.array([unit(1, 0), unit(1, 1)])
    # token 1 best = 1.0 (first vector); token 2 best = 0.7071 (second vector)
    assert abs(maxsim(query, page) - (1 + 2 ** -0.5)) < 1e-9


def test_qdrant_maxsim_matches_numpy():
    client = QdrantClient(":memory:")
    store.create_collection(client)
    pages = {200: np.array([unit(1, 0), unit(1, 1)]), 201: np.array([unit(0, 0, 1)])}
    client.upsert(store.COLLECTION, [
        models.PointStruct(id=p, vector={"pooled": v.mean(0).tolist(), "cells": v.tolist()}, payload={"page": p})
        for p, v in pages.items()
    ])
    query = np.array([unit(1, 0), unit(0, 1)])
    hits = dict(store.search_cells(client, query, top_k=2))
    assert abs(hits[200] - maxsim(query, pages[200])) < 1e-5
    assert hits[200] > hits[201]
