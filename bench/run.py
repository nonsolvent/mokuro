"""Times one mokuro install on the pages from bench/make_pages.py and scores its text against truth.json.

Usage: python bench/run.py <bench folder> <label>. Run it with the Python of the install to measure (this
fork, or another mokuro). Prints one JSON line. Each run starts from a fresh copy of the pages: no cache.
"""
from __future__ import annotations

import json
import resource
import shutil
import sys
import tempfile
import time
import unicodedata
from pathlib import Path


def normalize(text: str) -> str:
    # The same width rules as manga-ocr's clean-up, so only real reading errors count.
    text = "".join(text.split()).replace("…", "...")
    return unicodedata.normalize("NFKC", text)


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def score(pages: list, truth: dict) -> dict:
    errors = chars = exact = boxes = 0
    for page in pages:
        found = page["blocks"]
        for want in truth[Path(page["img_path"]).stem]:
            x0, y0, x1, y1 = want["box"]
            inside = [
                b for b in found
                if x0 - 25 <= (b["box"][0] + b["box"][2]) / 2 <= x1 + 25 and y0 - 25 <= (b["box"][1] + b["box"][3]) / 2 <= y1 + 25
            ]
            inside.sort(key=lambda b: (-b["box"][2], b["box"][1]) if want["vertical"] else (b["box"][1], b["box"][0]))
            got = normalize("".join(line for b in inside for line in b["lines"]))
            target = normalize("".join(want["lines"]))
            errors += distance(got, target)
            chars += len(target)
            exact += got == target
            boxes += 1
    return {"boxes": boxes, "chars": chars, "cer": round(100 * errors / chars, 2), "exact": round(100 * exact / boxes, 1)}


def main() -> None:
    bench, label = Path(sys.argv[1]), sys.argv[2]
    truth = json.loads((bench / "truth.json").read_text(encoding="utf-8"))
    from mokuro import MokuroGenerator
    from mokuro.volume import VolumeCollection

    with tempfile.TemporaryDirectory(dir=bench) as work:
        volume_dir = Path(work) / "Bench" / "vol"
        shutil.copytree(bench / "pages", volume_dir)
        collection = VolumeCollection()
        collection.add_path_in(volume_dir)
        for title in collection.titles.values():
            title.set_uuid()
        volume = next(iter(collection))
        generator = MokuroGenerator(force_cpu=True)
        start = time.perf_counter()
        generator.init_models()
        loaded = time.perf_counter()
        generator.process_volume(volume)
        done = time.perf_counter()
        generator.close()
        pages = json.loads(volume.path_mokuro.read_text(encoding="utf-8"))["pages"]
    peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    print(json.dumps({
        "label": label, "pages": len(pages), "load_s": round(loaded - start, 1), "pages_s": round(done - loaded, 1),
        "s_per_page": round((done - loaded) / len(pages), 2), "peak_mb": round(peak / 1024), **score(pages, truth),
    }), flush=True)


if __name__ == "__main__":
    main()
