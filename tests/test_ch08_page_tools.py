import numpy as np

from mmsearch import page_tools, storage


class FakeEmbedder:
    def embed_query(self, text):
        return np.ones((2, 128)) / np.sqrt(128), ["a", "b"]


def test_search_returns_page_images_in_rank_order_without_scores(monkeypatch):
    monkeypatch.setattr(page_tools.store, "search_cells", lambda client, v, k, f, t: [(200, 17.7), (201, 17.3)])
    monkeypatch.setattr(page_tools.store, "image_key", lambda client, page: storage.key_for(page))
    shown = []
    tools = page_tools.PageTools(FakeEmbedder(), client=None, show=shown.append)
    content = tools.search("relay K7")
    assert [b["type"] for b in content] == ["text", "image", "text", "image"]
    assert content[0]["text"] == "Page 200:" and content[2]["text"] == "Page 201:"
    assert "17.7" not in str([b for b in content if b["type"] == "text"])  # no scores for Claude
    assert "17.70" in shown[0]                                               # scores printed for us
    assert tools.seen == {200, 201}


def test_read_page_fetches_by_key_from_storage(monkeypatch):
    monkeypatch.setattr(page_tools.store, "image_key", lambda client, page: storage.key_for(page))
    tools = page_tools.PageTools(FakeEmbedder(), client=None, show=lambda s: None)
    content = tools.read_page(201)
    assert content[1]["source"]["media_type"] == "image/jpeg"
    assert storage.key_for(201) == "pages/n201.jpg"
    assert tools.seen == {201}
