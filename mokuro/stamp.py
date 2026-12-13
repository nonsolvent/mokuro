"""Which recognizer made a page, without importing torch (the app's finish step reads it).

Every page JSON and every .mokuro carries ``ocr_engine``. Only cached pages with the same model revision are resumed,
so a volume never mixes text from two models. The cache lives in ``_ocr_cpt/``, apart from upstream mokuro's ``_ocr/``.
"""
from mokuro._version import __version__

MODEL = "muscgab/manga-ocr-base-CPT-flex"
REVISION = "9cc15742f8dc37cb5222a6569839bc774dfc0392"
CACHE_DIR = "_ocr_cpt"
ENGINE = {"id": "mokuro-cpt", "generator": f"mokuro {__version__}", "model": MODEL, "model_revision": REVISION}


def is_current(page) -> bool:
    engine = page.get("ocr_engine") if isinstance(page, dict) else None
    return isinstance(engine, dict) and engine.get("id") == ENGINE["id"] and engine.get("model_revision") == REVISION
