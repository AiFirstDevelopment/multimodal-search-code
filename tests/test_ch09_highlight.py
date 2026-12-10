import numpy as np
from PIL import Image

from mmsearch import highlight
from mmsearch.model import PageVectors


def test_split_look_for():
    answer, words = highlight.split_look_for('It is K7 [p200].\n\nLook for: "K7 MANUAL DES ENG START"')
    assert answer == "It is K7 [p200]."
    assert words == "K7 MANUAL DES ENG START"


def test_cited_pages_in_order():
    assert highlight.cited_pages("A [p200]. B [p591]. C [p200].") == [200, 591]


def test_matched_cells_ignore_added_tokens():
    cells = np.eye(4, 128)                       # 4 cells, each pointing its own way
    page = PageVectors(np.vstack([np.zeros((1, 128)), cells]), first_cell=1, rows=2, cols=2)
    query = np.vstack([np.eye(4, 128)[2], np.eye(4, 128)[2], np.eye(4, 128)[0]])
    # Both words match cell 2 best; the highlight boxes the cell to its right, 3.
    assert highlight.matched_cells(query, ["K", "7", "<|endoftext|>"], page) == [3]


def test_draw_returns_page_and_zoom():
    page = PageVectors(np.zeros((4, 128)), 0, 2, 2)
    marked, zoom = highlight.draw(Image.new("L", (100, 100), 255), page, [3])
    assert marked.size == (100, 100) and zoom.width > 0


def test_cluster_keeps_the_largest_group_and_drops_a_stray_cell():
    # A 10 x 10 grid: three cells near the top left, one alone at the bottom right.
    assert sorted(highlight.cluster([0, 1, 12, 99], cols=10)) == [0, 1, 12]
