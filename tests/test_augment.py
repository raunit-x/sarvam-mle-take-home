import numpy as np
import pytest
from PIL import Image

from circuitbench.augment import CONDITIONS, LONG_SIDE, _rng, distort, perspective_corners


def photo(w=2000, h=1500):
    x = np.tile(np.linspace(60, 220, w), (h, 1)).astype(np.uint8)
    return Image.fromarray(x).convert("RGB")


@pytest.mark.parametrize("name", CONDITIONS)
def test_reproducible(name):
    a, b = distort(photo(), "c01", name), distort(photo(), "c01", name)
    assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("name", CONDITIONS)
def test_same_resolution_as_clean(name):
    assert sorted(distort(photo(), "c01", name).size) == sorted((LONG_SIDE, LONG_SIDE * 3 // 4))


def test_rotation_is_clockwise_not_mirrored():
    im = Image.new("RGB", (400, 300), "white")
    im.paste((255, 0, 0), (0, 0, 40, 40))  # top-left
    im.paste((0, 0, 255), (360, 0, 400, 40))  # top-right
    out = distort(im, "c01", "rotate90")
    assert out.size == (300, 400)
    assert out.getpixel((290, 10)) == (255, 0, 0)  # top-left -> top-right
    assert out.getpixel((290, 390)) == (0, 0, 255)  # top-right -> bottom-right


def test_perspective_never_crops_the_page():
    for i in range(1, 41):
        for x, y in perspective_corners(1200, 1600, _rng(f"c{i:02d}", "perspective")):
            assert 0 <= x < 1200 and 0 <= y < 1600


def test_graph_paper_only_adds_lines_and_stays_on_the_page():
    a = np.full((1200, 1600, 3), 210, np.uint8)
    a[100:1000:110] = 60  # printed rules
    a[1080:] = 20  # desk below the page
    a[300:700, 800:808] = (30, 30, 150)  # a wire
    before = a.astype(int)
    after = np.asarray(distort(Image.fromarray(a), "c01", "graph_paper")).astype(int)
    assert (after <= before).all()  # nothing erased
    assert np.array_equal(after[1100:], before[1100:])  # desk untouched
    changed = (after[:1000] < before[:1000] - 20).any(2)
    assert 0.02 < changed.mean() < 0.2  # thin lines, not a wash
    assert changed[150:160, 50:1550].any(0).sum() > 40  # upright lines too


def test_graph_paper_reaches_shadowed_corners():
    a = np.full((1200, 1600, 3), 210.0)
    a[100:1150:110] = 60
    a *= np.linspace(1, 0.35, 1200)[:, None, None]  # dark towards the bottom, as in c09
    before = a.astype(np.uint8)
    after = np.asarray(distort(Image.fromarray(before), "c01", "graph_paper"))
    bottom = (after[1160:1190].astype(int) < before[1160:1190].astype(int) - 8).any(0).any(1)
    assert bottom[:200].any() and bottom[-200:].any()
