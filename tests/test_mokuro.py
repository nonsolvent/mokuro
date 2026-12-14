"""The whole program on generated pages (bench/make_pages.py): no real manga in the tests."""
import json
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from bench.make_pages import fonts_available, make
from bench.run import score
from mokuro import stamp
from mokuro.run import run

ROOT = Path(__file__).resolve().parents[1]
needs_fonts = pytest.mark.skipif(not fonts_available(), reason="the Japanese fonts for the generated pages are missing")


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    folder = tmp_path_factory.mktemp("generated") / "pages"
    truth = make(folder, count=3, seed=7)
    return folder, truth


def volume_from(pages, tmp_path, name="vol1"):
    folder, truth = pages
    target = tmp_path / "Title" / name
    target.mkdir(parents=True)
    for image in folder.iterdir():
        (target / image.name).write_bytes(image.read_bytes())
    return target, truth


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@needs_fonts
def test_reads_the_generated_pages(pages, tmp_path):
    volume, truth = volume_from(pages, tmp_path)
    run(volume, force_cpu=True, disable_confirmation=True)

    data = load(volume.with_name("vol1.mokuro"))
    assert data["ocr_engine"] == stamp.ENGINE
    assert data["title"] == "Title" and data["volume"] == "vol1" and len(data["pages"]) == 3
    assert all(page["ocr_engine"] == stamp.ENGINE for page in data["pages"])
    result = score(data["pages"], truth)
    assert result["cer"] <= 1.0 and result["exact"] >= 90, result

    cache = volume.parent / stamp.CACHE_DIR / "vol1"
    assert sorted(p.name for p in cache.iterdir()) == ["001.json", "002.json", "003.json"]
    assert not (volume.parent / "_ocr").exists()
    html = volume.with_name("vol1.html").read_text(encoding="utf-8")
    # bokuno's viewer (overlay_generator), each line placed, the text in it, named "volume – title".
    assert 'id="spread"' in html and '"at":[{' in html and "<title>vol1 \u2013 Title</title>" in html
    assert data["pages"][0]["blocks"][0]["lines"][0] in html


@needs_fonts
def test_resumes_only_pages_of_the_same_model_revision(pages, tmp_path):
    volume, _ = volume_from(pages, tmp_path)
    cache = volume.parent / stamp.CACHE_DIR / "vol1"
    cache.mkdir(parents=True)
    kept = {"version": "0.4.0", "img_width": 1, "img_height": 1, "blocks": [], "ocr_engine": stamp.ENGINE, "kept": True}
    (cache / "001.json").write_text(json.dumps(kept))
    stale = {**kept, "ocr_engine": {**stamp.ENGINE, "model_revision": "older"}}
    (cache / "002.json").write_text(json.dumps(stale))
    (cache / "003.json").write_text(json.dumps({**kept, "ocr_engine": None}))  # upstream mokuro's pages have none

    run(volume, force_cpu=True, disable_confirmation=True, disable_ocr=True, legacy_html=False)

    assert load(cache / "001.json") == kept
    for name in ("002.json", "003.json"):
        page = load(cache / name)
        assert "kept" not in page and page["ocr_engine"] == stamp.ENGINE and page["img_width"] == 1000


@needs_fonts
def test_disable_ocr_writes_empty_pages_without_loading_a_model(pages, tmp_path):
    volume, _ = volume_from(pages, tmp_path)
    code = (
        "import sys; from mokuro.run import run;"
        "run(sys.argv[1], force_cpu=True, disable_confirmation=True, disable_ocr=True);"
        "assert 'manga_ocr_cpt.model' not in sys.modules and 'mokuro.recognizer' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code, str(volume)], check=True, cwd=ROOT)
    data = load(volume.with_name("vol1.mokuro"))
    assert [page["blocks"] for page in data["pages"]] == [[], [], []]
    assert [page["img_path"] for page in data["pages"]] == ["001.png", "002.png", "003.png"]
    assert volume.with_name("vol1.html").is_file()


@needs_fonts
@pytest.mark.parametrize("unzip", [False, True])
def test_zip_volumes(pages, tmp_path, unzip):
    folder, _ = pages
    archive = tmp_path / "Title" / "vol1.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as zf:
        for image in sorted(folder.iterdir()):
            zf.write(image, image.name)

    run(archive, force_cpu=True, disable_confirmation=True, disable_ocr=True, unzip=unzip, legacy_html=False)

    data = load(archive.with_name("vol1.mokuro"))
    assert len(data["pages"]) == 3
    assert archive.with_name("vol1").is_dir() == unzip


def test_writing_files_imports_no_torch():
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['transformers'] = None;"
        "import mokuro, mokuro.mokuro_generator, mokuro.volume, mokuro.utils, mokuro.stamp;"
        "import mokuro.legacy.overlay_generator;"
        "from mokuro import MokuroGenerator; MokuroGenerator.generate_mokuro_file"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_recognizer_input_packs_patches_and_grid():
    import numpy as np
    from PIL import Image

    from mokuro.recognizer import BUDGET, FEAT, ROW, preprocess

    tall = Image.fromarray(np.full((400, 40, 3), 200, np.uint8))
    wide = Image.fromarray(np.full((40, 400, 3), 30, np.uint8))
    rows = preprocess([tall, wide])
    assert rows.shape == (2, ROW) and ROW == BUDGET * FEAT + 2
    for row in rows:
        gh, gw = int(row[-2]), int(row[-1])
        assert gh * gw <= BUDGET
        assert not row[gh * gw * FEAT : -2].any()  # padding patches stay empty
    assert int(rows[0, -2]) > int(rows[0, -1]) and int(rows[1, -2]) < int(rows[1, -1])
    assert preprocess([]) is None


def test_post_process_matches_manga_ocr():
    from mokuro.recognizer import post_process

    assert post_process("ab 12…・・") == "ａｂ１２．．．．．"  # manga_ocr.ocr.post_process gives the same


def test_every_non_python_file_is_packaged():
    """A GitHub archive has no .git, so setuptools_scm finds nothing: pyproject.toml has to list them."""
    patterns = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["mokuro"]
    packaged = {p for pattern in patterns for p in (ROOT / "mokuro").glob(pattern)}
    files = {p for p in (ROOT / "mokuro").rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".py"}
    assert files == packaged


def test_stamp_matches_the_pinned_model():
    from mokuro import recognizer

    assert recognizer.MODEL == stamp.MODEL and recognizer.REVISION == stamp.REVISION
    assert stamp.ENGINE["model"] == stamp.MODEL and stamp.ENGINE["model_revision"] == stamp.REVISION
