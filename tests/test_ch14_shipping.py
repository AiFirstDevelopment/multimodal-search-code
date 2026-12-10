from mmsearch import store


def test_open_db_uses_a_server_when_qdrant_url_is_set(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    client = store.open_db()
    assert "localhost:6333" in str(client._client.rest_uri)


def test_payload_records_model_and_fingerprint():
    entry = {"n": 200, "image": "pages/n200.jpg", "kind": "diagram", "caption": "Figure 2.2-40. Descent Engine"}
    p = store.payload(entry, 31, 24, 4)
    assert p["model"] == "vidore/colqwen2-v1.0-hf"
    assert len(p["image_sha256"]) == 64
