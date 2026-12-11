import numpy as np
from PIL import Image

from mmsearch import highlight, split


def test_ink_box_finds_the_dark_pixels_in_the_window():
    gray = np.full((20, 30), 255, dtype=np.uint8)
    gray[5:8, 12:15] = 0          # the label
    gray[0, 0] = 0                # a speck outside the window
    assert split.ink_box(gray, (10, 3, 20, 10)) == (12, 5, 15, 8)


def test_cells_under_one_cell_and_a_box_cut_by_an_edge():
    # A 100 x 100 page in 2 x 2 cells of 50 pixels.
    assert split.cells_under((10, 10, 20, 20), 2, 2, 100, 100) == [0]
    assert split.cells_under((45, 10, 55, 20), 2, 2, 100, 100) == [0, 1]       # the edge at x 50 cuts it
    assert split.cells_under((45, 45, 55, 55), 2, 2, 100, 100) == [0, 1, 2, 3]  # four cells meet on it
    assert split.cells_under((40, 10, 50, 20), 2, 2, 100, 100) == [0]          # ends right at the edge


def test_moved_shifts_the_page_on_white():
    img = Image.new("RGB", (4, 3), "white")
    img.putpixel((1, 1), (0, 0, 0))
    out = split.moved(img, 2, -1)
    assert out.size == (4, 3)
    assert out.getpixel((3, 0)) == (0, 0, 0)
    assert out.getpixel((1, 1)) == (255, 255, 255)


def test_ink_lost_counts_pixels_pushed_off_the_page():
    gray = np.full((10, 10), 255, dtype=np.uint8)
    gray[0, 9] = 0   # top right
    gray[5, 5] = 0   # middle
    assert split.ink_lost(gray, 1, 0) == 1     # right: the top right pixel goes
    assert split.ink_lost(gray, 0, -1) == 1    # up: so does it
    assert split.ink_lost(gray, -1, 1) == 0


def test_change_is_zero_for_the_same_vector_and_one_for_a_right_angle():
    a = np.eye(3, 4)
    b = np.vstack([a[0], a[2], a[2]])
    assert np.allclose(split.change(a, b), [0, 1, 0])


def test_rings_group_cells_by_distance():
    # A 5 x 5 grid, the centre cell 12 changed by 1, its 8 neighbours by 0.5, the rest by 0.
    values = np.zeros(25)
    values[[6, 7, 8, 11, 13, 16, 17, 18]] = 0.5
    values[12] = 1.0
    out = split.rings(values, 5, 5, 12, up_to=1)
    assert out == [(0, 1, 1.0, 1.0), (1, 8, 0.5, 0.5), (2, 16, 0.0, 0.0)]


def test_around_takes_the_neighbours():
    assert split.around([4], 3, 3) == list(range(9))
    assert split.around([0], 3, 3) == [0, 1, 3, 4]


def test_rank():
    assert split.rank({1: 0.5, 2: 0.9, 3: 0.7}, 3) == 2


def test_box_holds():
    # Cells of 10 x 10 pixels; the box covers rows 1-2 and columns 1-3.
    assert split.box_holds((1, 1, 3, 4), 10, 10, (12, 12, 38, 28))
    assert not split.box_holds((1, 1, 3, 4), 10, 10, (12, 12, 42, 28))


def test_box_cells_pads_the_largest_group():
    # A 10 x 10 grid: cells 22 and 23 together, 99 alone; one cell to spare all round.
    assert highlight.box_cells([22, 23, 99], 10, 10) == (1, 1, 4, 5)
    assert highlight.box_cells([0], 10, 10) == (0, 0, 2, 2)    # the page's edge stops the margin


def test_moves_and_which_cut_the_real_k7():
    # K7's dark pixels on page 200 (1,200 x 1,533, 31 x 24 cells), right and bottom one past the end.
    k7 = (484, 300, 496, 309)
    ms = split.moves()
    assert len(ms) == 55 and len(set(ms)) == 55
    assert all(dx >= 0 and dy <= 0 for dx, dy in ms)   # right and up only
    cut = [m for m in ms if len(split.cells_under((k7[0] + m[0], k7[1] + m[1], k7[2] + m[0], k7[3] + m[1]),
                                                  31, 24, 1200, 1533)) > 1]
    assert len(cut) == 15
    assert (10, 0) in cut and (0, -2) not in cut


def test_ink_per_cell_splits_a_label_at_the_edge():
    # A 100 x 100 page in 2 x 2 cells; a label 4 pixels wide at x 46 to 49, moved 2 pixels right.
    gray = np.full((100, 100), 255, dtype=np.uint8)
    gray[10:12, 46:50] = 0
    assert split.ink_per_cell(gray, (46, 10, 50, 12), 2, 2) == {0: 8}
    assert split.ink_per_cell(gray, (46, 10, 50, 12), 2, 2, dx=2) == {0: 4, 1: 4}


def test_cells_under_fractional_cells():
    # Cells 49.45 pixels tall, as on page 200: y 296 is in row 5, y 297 in row 6.
    assert split.cells_under((0, 296, 1, 297), 31, 24, 1200, 1533) == [5 * 24]
    assert split.cells_under((0, 296, 1, 298), 31, 24, 1200, 1533) == [5 * 24, 6 * 24]
