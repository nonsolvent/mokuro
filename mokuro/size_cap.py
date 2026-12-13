"""Big text capped in the .mokuro: font_size and the line quads readers size text from.

Mokuro Reader (its default font mode) ignores font_size when a block has lines_coords: it sizes
each line from its quad, never larger than the quad is thick. So a big sound effect shows at its
full detected size there. This caps both at MAX_FONT_SIZE: font_size (the detected value stays in
font_size_raw), and each quad's thickness, about its centre line and keeping its direction and
length. Smaller text is left as it is. The page cache keeps the detected values; only the .mokuro
gets the capped ones.

Fork addition (mokuromanager); the same cap as bokuno's Fast model.
"""

MAX_FONT_SIZE = 40


def _mid(a, b):
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]


def _toward(point, centre, factor):
    return [centre[0] + (point[0] - centre[0]) * factor, centre[1] + (point[1] - centre[1]) * factor]


def cap_quad(quad, vertical, cap=MAX_FONT_SIZE):
    """A line quad (top-left, top-right, bottom-right, bottom-left) no thicker than `cap` across
    the text. The two edges that cross the text shrink about their midpoints, so the line keeps
    its centre line, length and tilt; a quad within the cap comes back unchanged."""
    if not isinstance(quad, list) or len(quad) != 4:
        return quad
    p0, p1, p2, p3 = quad
    if vertical:  # across = left to right: the top and bottom edges shrink
        across = ((p1[0] + p2[0] - p0[0] - p3[0]) / 2, (p1[1] + p2[1] - p0[1] - p3[1]) / 2)
        ends = ((p0, p1), (p3, p2))
    else:  # across = top to bottom: the left and right edges shrink
        across = ((p3[0] + p2[0] - p0[0] - p1[0]) / 2, (p3[1] + p2[1] - p0[1] - p1[1]) / 2)
        ends = ((p0, p3), (p1, p2))
    thickness = (across[0] ** 2 + across[1] ** 2) ** 0.5
    if thickness <= cap:
        return quad
    factor = cap / thickness
    (a, b), (c, d) = ends
    m1, m2 = _mid(a, b), _mid(c, d)
    a, b, c, d = (_toward(a, m1, factor), _toward(b, m1, factor), _toward(c, m2, factor), _toward(d, m2, factor))
    if vertical:  # a, b = p0, p1; c, d = p3, p2
        out = [a, b, d, c]
    else:  # a, b = p0, p3; c, d = p1, p2
        out = [a, c, d, b]
    return [[round(x, 1), round(y, 1)] for x, y in out]


def cap_block(block):
    """A block as the .mokuro has it: big text capped (see the module)."""
    block = dict(block)
    size = block.get("font_size")
    if size is not None:
        block["font_size"] = min(size, MAX_FONT_SIZE)
        block["font_size_raw"] = block.get("font_size_raw", size)
    if block.get("lines_coords"):
        vertical = bool(block.get("vertical"))
        block["lines_coords"] = [cap_quad(quad, vertical) for quad in block["lines_coords"]]
    return block


def cap_page(page):
    page = dict(page)
    page["blocks"] = [cap_block(block) for block in page.get("blocks", [])]
    return page
