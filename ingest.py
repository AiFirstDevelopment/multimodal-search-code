"""Chapters 5 and 6: put every page into the vector database.

uv run ingest.py
"""
from qdrant_client import models

from mmsearch import store
from mmsearch.corpus import catalogue
from mmsearch.model import Embedder
from mmsearch.pages import embed_corpus
from mmsearch.vectors import mean_vector

pages = embed_corpus(Embedder())
client = store.open_db()
store.create_collection(client)

points = []
for entry in catalogue():
    pv = pages[entry["n"]]
    points.append(models.PointStruct(
        id=entry["n"],  # the point's id is the page id
        vector={
            "pooled": mean_vector(pv.cells).tolist(),  # one vector: the average of the cells
            "cells": pv.vectors.tolist(),               # all 755 vectors, for MaxSim
        },
        payload=store.payload(entry, pv.rows, pv.cols, pv.first_cell),
    ))
client.upsert(store.COLLECTION, points)

info = client.get_collection(store.COLLECTION)
print(f"collection {store.COLLECTION!r}: {info.points_count} points")
print("one point:", client.retrieve(store.COLLECTION, [200])[0].payload)
