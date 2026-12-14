# mokuro (GolyBidoof's fork, reading with manga-ocr-base-CPT-flex)

Read Japanese manga with selectable text in a browser. This is
[GolyBidoof/mokuro](https://github.com/GolyBidoof/mokuro) (0.4.0, his faster rewrite of
[kha-white/mokuro](https://github.com/kha-white/mokuro)) with one change: the text is read by
[manga-ocr-base-CPT-flex](https://huggingface.co/muscgab/manga-ocr-base-CPT-flex) instead of manga-ocr-base.

Made for [mokuro manager](https://github.com/nonsolvent/mokuromanager), and works on its own like any mokuro.

## What changed

- **Recognizer:** CPT-flex is manga-ocr-base retrained (same network, 111M parameters) with a 6,817-character
  vocabulary and input that keeps each crop's aspect ratio. It decodes greedily, so GolyBidoof's custom beam
  search is removed. It runs with the author's [manga-ocr-CPT](https://github.com/muscgab/manga-ocr-CPT) code;
  `transformers` and manga-ocr are no longer needed. manga-ocr's text clean-up is kept, so the text looks
  like any other mokuro output.
- **Big text capped in the `.mokuro`** (`size_cap.py`): `font_size` and each line quad's thickness are capped at
  40 px (the detected size stays in `font_size_raw`; the page cache keeps what was detected). Mokuro Reader
  sizes text from the quads, so a big sound effect no longer fills the screen there. Smaller text is unchanged.
- **The HTML is bokuno's viewer** (`legacy/overlay_generator.py`, MIT, from [bokuno](https://github.com/nonsolvent/bokuno)), so both of mokuromanager's models give the same page: dark view, tap or keys to turn pages, two-page spreads, pinch zoom on phones, T for all text. mokuro's own overlay page (`script.js`, `styles.css`) is gone.
- **The HTML lays lines out as Mokuro Reader does** (`legacy/line_layout.py`): each line on its own quad, sized
  from the step between characters (one size per balloon), letter-spaced to fill it, tilted quads turned, `...`
  shown as `…`. The old page flowed a balloon's lines at one block size, clamped to 12–32 px. Checked against the
  real reader: same size, same tilt, characters within 2 px. Blocks with smaller letters lie on top where boxes
  overlap (a block's largest letters decide), instead of the smaller box.
- **Everything else is GolyBidoof's:** comic-text-detector, line crops, the parallel page pipeline, lazy mask
  refinement, CPU shards, and the `.mokuro` format.
- **Page cache:** `_ocr_cpt/<volume>/` instead of `_ocr/`, and every page and `.mokuro` carries `ocr_engine`
  (model and revision). Only cached pages of the same model revision are resumed, so a volume never mixes
  text from two models.
- **No torch for writing files:** the package, its file handling and the HTML writer import torch only when
  OCR runs.
- **Packaging:** the viewer's files are listed in `pyproject.toml`, so installs from a GitHub archive work.

## Benchmark

GolyBidoof's 0.4.0 (manga-ocr-base) against this fork, CPU only (`--force_cpu`), default settings,
24 generated pages (127 text boxes, 1,276 characters). Three runs each, alternating; medians. Model files
already downloaded. AMD Ryzen 5 PRO 5675U (6 cores), 7 GB RAM, PyTorch 2.10 (CPU).

| | GolyBidoof 0.4.0 | This fork |
|---|---|---|
| Model load | 8.0 s | 8.3 s |
| Time per page | 3.86 s | 3.91 s |
| Peak memory | 1,598 MB | 1,550 MB |
| Character error rate | 0.55% | 0.16% |
| Text boxes read exactly | 96.1% | 98.4% |

Speed and memory are the same within run-to-run noise; the text has about a third of the errors.
To reproduce: `python bench/make_pages.py <folder>/pages`, then `python bench/run.py <folder> <label>`
with the Python of each install.

## Installation

Python 3.10+, with PyTorch installed for your hardware ([pytorch.org](https://pytorch.org/get-started/locally/)).

```commandline
pip3 install https://github.com/nonsolvent/mokuro/archive/refs/heads/master.tar.gz
```

The model (444 MB) and the text detector are downloaded on first use.

## Usage

```bash
mokuro /path/to/manga/vol1
mokuro --parent_dir /path/to/manga
```

Flags are GolyBidoof's (`--force_cpu`, `--disable_confirmation`, `--ignore_errors`, `--no_cache`,
`--num_workers`, `--ocr_batch_size`, ...). `--num_beams` no longer does anything, and `--fp16` only puts the
decoder in half precision on CUDA (CPT-flex's encoder already runs in fp16 there).
See [GolyBidoof's README](https://github.com/GolyBidoof/mokuro#readme) for the pipeline and its options.

## License and credits

- Code: **GPL-3.0** ([LICENSE](LICENSE)), as upstream mokuro.
- [kha-white/mokuro](https://github.com/kha-white/mokuro) by Maciej Budyś; the rewrite by
  [GolyBidoof](https://github.com/GolyBidoof/mokuro).
- Recognizer: [manga-ocr-base-CPT-flex](https://huggingface.co/muscgab/manga-ocr-base-CPT-flex) by muscgab.
  Weights **CC BY-NC-SA 4.0** (no commercial use without permission); inference code Apache-2.0.
- Text detection: [comic-text-detector](https://github.com/dmMaze/comic-text-detector);
  text segmentation: [Manga-Text-Segmentation](https://github.com/juvian/Manga-Text-Segmentation).
