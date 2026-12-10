import numpy as np
from PIL import Image

from mmsearch.grid import cell_box, draw_grid
from mmsearch.model import PageVectors


def test_cells_are_the_vectors_after_the_prompt():
    vectors = np.arange(10 * 2, dtype=np.float32).reshape(10, 2)
    pv = PageVectors(vectors, first_cell=2, rows=2, cols=3)
    assert pv.cells.shape == (6, 2)
    assert pv.cells[0].tolist() == vectors[2].tolist()


def test_cell_box_maps_index_to_pixels():
    # cell 4 of a 2 x 3 grid is row 1, column 1
    assert cell_box(4, rows=2, cols=3, width=300, height=200) == (100, 100, 200, 200)


def test_draw_grid_keeps_size():
    img = Image.new("L", (60, 40), 255)
    assert draw_grid(img, 4, 6).size == (60, 40)
