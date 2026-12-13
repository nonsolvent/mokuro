import json

from mokuro.mokuro_generator import MokuroGenerator
from mokuro.size_cap import MAX_FONT_SIZE, cap_quad
from mokuro.volume import VolumeCollection


def _thickness(quad, vertical):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    dx, dy = ((x1 + x2 - x0 - x3) / 2, (y1 + y2 - y0 - y3) / 2) if vertical else ((x3 + x2 - x0 - x1) / 2, (y3 + y2 - y0 - y1) / 2)
    return (dx * dx + dy * dy) ** 0.5


def test_thick_quads_are_capped_about_their_centre_line_and_keep_their_tilt():
    tilted = [[100, 100], [180, 110], [150, 500], [70, 490]]  # 80 px thick, leaning
    capped = cap_quad(tilted, vertical=True)
    assert abs(_thickness(capped, True) - MAX_FONT_SIZE) < 0.2
    centre = lambda q: (sum(p[0] for p in q) / 4, sum(p[1] for p in q) / 4)
    assert all(abs(a - b) < 0.2 for a, b in zip(centre(capped), centre(tilted)))
    # Same direction along the text: the top and bottom edge midpoints stay where they were.
    assert capped[0][0] + capped[1][0] == tilted[0][0] + tilted[1][0]
    flat = [[0, 0], [400, 0], [400, 100], [0, 100]]
    assert cap_quad(flat, vertical=False) == [[0, 30], [400, 30], [400, 70], [0, 70]]
    small = [[0, 0], [30, 0], [30, 200], [0, 200]]
    assert cap_quad(small, vertical=True) is small


def test_the_mokuro_file_caps_big_text_and_the_cache_keeps_it(tmp_path):
    volume_dir = tmp_path / "Title" / "Vol"
    volume_dir.mkdir(parents=True)
    (volume_dir / "1.png").write_bytes(b"")
    cache = tmp_path / "Title" / "_ocr_cpt" / "Vol"
    cache.mkdir(parents=True)
    big = {"box": [0, 0, 90, 400], "vertical": True, "font_size": 88, "lines": ["ドン"],
           "lines_coords": [[[0, 0], [90, 0], [90, 400], [0, 400]]]}
    small = {"box": [100, 0, 120, 100], "vertical": True, "font_size": 9, "lines": ["小"],
             "lines_coords": [[[100, 0], [120, 0], [120, 100], [100, 100]]]}
    (cache / "1.json").write_text(json.dumps({"version": "x", "img_width": 200, "img_height": 400, "blocks": [big, small]}))
    collection = VolumeCollection()  # as mokuromanager's finish.py does after Colab
    collection.add_path_in(volume_dir)
    for title in collection.titles.values():
        title.set_uuid()
    volume = next(iter(collection))
    MokuroGenerator.generate_mokuro_file(volume)
    blocks = json.loads(volume.path_mokuro.read_text(encoding="utf-8"))["pages"][0]["blocks"]
    assert [(b["font_size"], b["font_size_raw"]) for b in blocks] == [(MAX_FONT_SIZE, 88), (9, 9)]
    assert blocks[0]["lines_coords"] == [[[25.0, 0.0], [65.0, 0.0], [65.0, 400.0], [25.0, 400.0]]]
    assert blocks[1]["lines_coords"] == small["lines_coords"]
    assert json.loads((cache / "1.json").read_text())["blocks"][0] == big


def test_smaller_letters_lie_on_top_whatever_the_box_size():
    from mokuro.legacy.overlay_generator import stacking

    col = lambda x, w, h, y=0: [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    sfx = {"box": [0, 0, 90, 270], "vertical": True, "font_size": 90, "lines": ["ドドド"], "lines_coords": [col(0, 90, 270)]}
    # A big box of 30 px letters, with one 60 px line: its largest letters (60) decide.
    mixed = {"box": [100, 0, 400, 400], "vertical": True, "font_size": 30, "lines": ["あいう", "えおかきくけこさし"],
             "lines_coords": [col(100, 60, 180), col(200, 30, 270)]}
    talk = {"box": [0, 0, 500, 500], "vertical": True, "font_size": 30, "lines": ["今日はとても"], "lines_coords": [col(0, 30, 180)]}
    note = {"box": [0, 0, 30, 180], "vertical": True, "font_size": 30, "lines": ["今日はとても"], "lines_coords": [col(0, 30, 180)]}
    z = stacking([sfx, mixed, talk, note])
    assert z[0] < z[1] < z[2] < z[3]
