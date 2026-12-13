"""Where each line's text goes in the html: on its own line quad, as readers of the .mokuro place it.

Mokuro Reader (its default font mode) places every line of a block on its `lines_coords` quad,
sizes it from the step between characters along the quad (never more than the quad is thick, one
step and one size per balloon), and turns a tilted quad. The html follows the same rules, so a
volume looks the same in both. Fork addition (mokuromanager); the same rules as bokuno's viewer
(github.com/nonsolvent/bokuno, `lines.py`, MIT), plus tilted lines, which bokuno doesn't write.
"""

import math

# Text larger than this is drawn at this size (the .mokuro is capped the same way: size_cap).
from mokuro.size_cap import MAX_FONT_SIZE

# One size per balloon. A line whose size is below this share of the block's is small print (an
# aside) and keeps its own size.
SMALL_SHARE = 0.7
# A line takes the block's size when its quad can carry it: at most this much over its own step,
# and this much over its thickness.
PITCH_SLACK = 1.15
THICKNESS_SLACK = 1.2
# Letter spacing outside this range (in em) means the text and its quad disagree: drawn unspaced.
MIN_SPACING_EM = -0.35
MAX_SPACING_EM = 1.5
# A line whose inset-corrected length keeps less than this share of its text has no usable insets.
MIN_CELL_SHARE = 0.25
# The lines of a balloon are set at one step. The step comes from the lines with at least this
# many characters (all of them when none is that long); a line takes it when, at that step, its
# text ends within PITCH_SLACK_CELLS characters (or PITCH_SLACK_SHARE of its length) of its quad.
SHARED_PITCH_MIN_CELLS = 4
PITCH_SLACK_CELLS = 0.75
PITCH_SLACK_SHARE = 0.02
# A quad is drawn tilted only past this angle (degrees), and only when the tilt moves the line's
# end sideways by more than this share of its thickness: corner noise on a short line is no tilt.
MIN_TILT_DEGREES = 2
MIN_TILT_SHIFT = 0.35

# How much of its em a glyph leaves empty before and after its ink, along the text: the quad ends
# at the ink, not at the character's cell. Measured values for Japanese print and Noto CJK.
_INSETS = [
    ("。、．，｡､", (0.06, 0.68)),
    ("」』）】〕〉》］｝", (0.08, 0.62)),
    ("「『（【〔〈《［｛", (0.66, 0.02)),
    ("一", (0.42, 0.47)),
    ("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ", (0.26, 0.25)),
    ("ー―", (0.06, 0.03)),
    ("！？!?", (0.15, 0.09)),
    ("…‥", (0.09, 0.06)),
]
_KANA = ((0x3041, 0x309F, (0.11, 0.10)), (0x30A0, 0x30FF, (0.12, 0.08)))
_KANJI = (0.05, 0.05)


def _inset(char):
    for chars, pair in _INSETS:
        if char in chars:
            return pair
    code = ord(char)
    for low, high, pair in _KANA:
        if low <= code <= high:
            return pair
    if 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF:
        return _KANJI
    return (0.0, 0.0)


def shown(text):
    """The text as readers draw it: three periods, ASCII or full-width, are one ellipsis."""
    return text.replace("...", "…").replace("．．．", "…")


def advance(text):
    """Length of the text in em: full-width characters 1, half-width ones about 0.55."""
    return sum(0.55 if ord(c) < 0x2000 or 0xFF61 <= ord(c) <= 0xFF9F else 1.0 for c in text)


def frame(quad, vertical):
    """(cx, cy, main, cross, angle): the quad's centre, its extent along and across the text (from
    its edge midpoints), and the angle (degrees, clockwise) it is drawn turned by; 0 when upright."""
    try:
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = [(float(p[0]), float(p[1])) for p in quad]
    except (TypeError, ValueError):
        return None
    hx, hy = (x1 + x2 - x0 - x3) / 2, (y1 + y2 - y0 - y3) / 2  # left edge midpoint to right
    vx, vy = (x2 + x3 - x0 - x1) / 2, (y2 + y3 - y0 - y1) / 2  # top edge midpoint to bottom
    h, v = math.hypot(hx, hy), math.hypot(vx, vy)
    if h <= 0 or v <= 0:
        return None
    main, cross = (v, h) if vertical else (h, v)
    angle = math.degrees(math.atan2(-vx, vy) if vertical else math.atan2(hy, hx))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    if abs(angle) < MIN_TILT_DEGREES or abs(math.sin(math.radians(angle))) * main <= MIN_TILT_SHIFT * cross:
        angle = 0.0
    return (x0 + x1 + x2 + x3) / 4, (y0 + y1 + y2 + y3) / 4, main, cross, angle


def _weighted_median(values, weights):
    order = sorted(range(len(values)), key=lambda i: values[i])
    total = sum(weights)
    running = 0.0
    for i in order:
        running += weights[i]
        if running >= total / 2:
            return values[i]
    return values[order[-1]]


def _pitch(main, cross, text):
    """(pitch, lead, trail): the step between characters that fills the line. Text spread wider
    than it is thick keeps glyphs as big as the quad is thick; the rest goes between them."""
    em, count = advance(text), len(text)
    if not text or em <= 0 or main <= 0 or cross <= 0:
        return None
    lead, trail = _inset(text[0])[0], _inset(text[-1])[1]
    cells = em - lead - trail
    if cells < MIN_CELL_SHARE * em:
        lead = trail = 0.0
        cells = em
    pitch = main / cells
    if pitch > cross and count >= 2:
        pitch = cross + (main - cells * cross) / (count - 1)
    return pitch, lead, trail


def _ink_length(line, pitch):
    glyph = min(pitch, line["cross"]) if line["count"] >= 2 else pitch
    return line["em"] * glyph + (line["count"] - 1) * (pitch - glyph) - (line["lead"] + line["trail"]) * glyph


def _share_pitch(measured):
    waiting = [m for m in measured if m["pitch"] is not None]
    while waiting:
        long = [m for m in waiting if m["em"] - m["lead"] - m["trail"] >= SHARED_PITCH_MIN_CELLS]
        pool = long or waiting
        shared = _weighted_median([m["pitch"] for m in pool], [max(m["count"], 1) for m in pool])
        rest = []
        for m in waiting:
            miss = abs(_ink_length(m, shared) - m["main"])
            if m["pitch"] == shared or miss <= max(PITCH_SLACK_CELLS * shared, PITCH_SLACK_SHARE * m["main"]):
                m["pitch"] = shared
            else:
                rest.append(m)
        waiting = rest


def _measure(block):
    """Each line's quad measured (length, thickness, step, own size), or None without usable lines_coords."""
    coords = block.get("lines_coords") or []
    lines = [shown(line) for line in block.get("lines") or []]
    if not coords or len(coords) != len(lines):
        return None
    vertical = bool(block.get("vertical"))
    measured = []
    for quad, text in zip(coords, lines):
        f = frame(quad, vertical)
        if f is None:
            return None
        cx, cy, main, cross, angle = f
        found = _pitch(main, cross, text)
        pitch, lead, trail = found if found else (cross, 0.0, 0.0)
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        measured.append({
            "bbox": (min(xs), min(ys), max(xs), max(ys)), "centre": (cx, cy), "angle": angle,
            "main": main, "cross": cross, "text": text, "em": advance(text), "count": len(text),
            "pitch": pitch if found else None, "lead": lead, "trail": trail, "area": main * cross,
        })
    _share_pitch(measured)
    for m in measured:
        m["own"] = min(m["cross"], m["pitch"] if m["pitch"] is not None else m["cross"])
    return measured


def layout_block(block):
    """Each line's place relative to the block's box, page px: x, y (the text run's top-left
    before any turn), fs (font size), ls (letter spacing), and for a tilted line rot (degrees)
    with ox, oy (the turn's centre, from x, y). None without usable lines_coords."""
    measured = _measure(block)
    if measured is None:
        return None
    vertical = bool(block.get("vertical"))
    bx, by = block["box"][0], block["box"][1]

    reference = _weighted_median([m["own"] for m in measured], [m["area"] for m in measured])
    body = [m for m in measured if m["own"] >= SMALL_SHARE * reference]
    size = _weighted_median([m["own"] for m in body], [m["area"] for m in body]) if body else reference

    result = []
    for m in measured:
        fits = (
            m["pitch"] is not None
            and size <= m["pitch"] * PITCH_SLACK
            and size <= m["cross"] * THICKNESS_SLACK
            and m["own"] >= SMALL_SHARE * reference
        )
        fs = min(size if fits else m["own"], MAX_FONT_SIZE)
        ls, start = 0.0, 0.0
        if m["pitch"] is not None:
            spacing = m["pitch"] - fs
            if MIN_SPACING_EM <= spacing / fs <= MAX_SPACING_EM:
                glyph = min(m["pitch"], m["cross"])
                ls = spacing if m["count"] >= 2 else 0.0
                start = (glyph - fs) / 2 - m["lead"] * glyph
        line = {"fs": round(fs, 2), "ls": round(ls, 2)}
        if m["angle"]:
            # A box of the line's length and thickness about the quad's centre: the run starts
            # along it, centred across it, and the whole is turned about the centre.
            cx, cy = m["centre"]
            w, h = (m["cross"], m["main"]) if vertical else (m["main"], m["cross"])
            left, top = cx - w / 2, cy - h / 2
            x, y = (left + (w - fs) / 2, top + start) if vertical else (left + start, top + (h - fs) / 2)
            line.update(rot=round(m["angle"], 2), ox=round(cx - x, 1), oy=round(cy - y, 1))
        else:
            x0, y0, x1, y1 = m["bbox"]
            x, y = ((x0 + x1) / 2 - fs / 2, y0 + start) if vertical else (x0 + start, (y0 + y1) / 2 - fs / 2)
        line.update(x=round(x - bx, 1), y=round(y - by, 1))
        result.append(line)
    return result


def largest_letters(block):
    """The size of the largest letters in the block, from its own line quads (a balloon may mix
    sizes). Where the quads were capped, the detected size (font_size_raw) tells big text apart."""
    measured = _measure(block)
    detected = block.get("font_size_raw") or block.get("font_size") or 0
    if not measured:
        return detected
    largest = max(m["own"] for m in measured)
    return max(largest, detected) if largest >= MAX_FONT_SIZE - 0.5 else largest
