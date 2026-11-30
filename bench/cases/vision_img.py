"""Synthetic images for the vision suite (bench/cases/vision.py), drawn in pure Python: an RGB canvas with a few
primitives (rectangle, circle, triangle, line, grid, text) and an 8-bit RGB PNG encoder (`struct` and `zlib` only).

The text is drawn with a hand-written 5x7 glyph table (A-Z, 0-9, space and `- : . [ ] =`), scaled by an integer
factor; nothing comes from a font file. A canvas is the same bytes on every build: no randomness, a fixed zlib level.
Nothing is drawn at import time."""

import base64
import struct
import zlib

GLYPH_W, GLYPH_H = 5, 7
ZLIB_LEVEL = 9
PNG_MIME = "image/png"

WHITE = (255, 255, 255)
BLACK = (20, 20, 20)

# Each glyph is 7 rows of 5 columns, "#" for ink.
FONT = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": ("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": ("..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    ":": (".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", ".##..", ".##.."),
    "[": (".###.", ".#...", ".#...", ".#...", ".#...", ".#...", ".###."),
    "]": (".###.", "...#.", "...#.", "...#.", "...#.", "...#.", ".###."),
    "=": (".....", ".....", "#####", ".....", "#####", ".....", "....."),
    " ": (".....",) * GLYPH_H,
}


def text_width(text, scale):
    """The width in pixels of `text` drawn at `scale`: one blank column between glyphs, none after the last."""
    return max(0, (len(text) * (GLYPH_W + 1) - 1) * scale)


class Canvas:
    """An RGB image of `width` x `height` filled with `background`; every primitive clips at the edges."""

    def __init__(self, width, height, background=WHITE):
        self.width, self.height = width, height
        self.pixels = bytearray(bytes(background) * (width * height))

    def point(self, x, y, color):
        if 0 <= x < self.width and 0 <= y < self.height:
            i = 3 * (y * self.width + x)
            self.pixels[i:i + 3] = bytes(color)

    def rect(self, x0, y0, x1, y1, color):
        """Fill the rectangle from (x0, y0) up to, not including, (x1, y1)."""
        x0, x1 = max(0, x0), min(self.width, x1)
        if x1 <= x0:
            return
        row = bytes(color) * (x1 - x0)
        for y in range(max(0, y0), min(self.height, y1)):
            i = 3 * (y * self.width + x0)
            self.pixels[i:i + len(row)] = row

    def circle(self, cx, cy, r, color):
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    self.point(x, y, color)

    def triangle(self, a, b, c, color):
        """Fill the triangle with corners `a`, `b`, `c` ((x, y) each): a pixel is in when its centre is on the inner
        side of all three edges."""
        xs, ys = (a[0], b[0], c[0]), (a[1], b[1], c[1])

        def side(p, q, x, y):
            return (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])

        for y in range(min(ys), max(ys) + 1):
            for x in range(min(xs), max(xs) + 1):
                s = (side(a, b, x, y), side(b, c, x, y), side(c, a, x, y))
                if all(v >= 0 for v in s) or all(v <= 0 for v in s):
                    self.point(x, y, color)

    def line(self, x0, y0, x1, y1, color, width=1):
        """A straight line `width` pixels thick (Bresenham, each step a `width` square)."""
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err = dx + dy
        while True:
            self.rect(x0, y0, x0 + width, y0 + width, color)
            if x0 == x1 and y0 == y1:
                return
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def grid(self, x, y, cols, rows, cell, color, width=2):
        """The lines of a `cols` x `rows` grid of square cells of `cell` pixels, its top-left corner at (x, y)."""
        for i in range(cols + 1):
            self.rect(x + i * cell, y, x + i * cell + width, y + rows * cell + width, color)
        for j in range(rows + 1):
            self.rect(x, y + j * cell, x + cols * cell + width, y + j * cell + width, color)

    def text(self, x, y, text, scale, color=BLACK):
        """Draw `text` (characters of FONT only; KeyError otherwise) with its top-left corner at (x, y)."""
        for k, ch in enumerate(text):
            left = x + k * (GLYPH_W + 1) * scale
            for row, bits in enumerate(FONT[ch]):
                for col, bit in enumerate(bits):
                    if bit == "#":
                        self.rect(left + col * scale, y + row * scale, left + (col + 1) * scale,
                                  y + (row + 1) * scale, color)

    def png(self):
        """The canvas as PNG bytes: 8-bit RGB, no interlace, filter 0 on every row, one IDAT chunk."""
        stride = 3 * self.width
        raw = b"".join(b"\x00" + bytes(self.pixels[y * stride:(y + 1) * stride]) for y in range(self.height))
        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, ZLIB_LEVEL))
                + _chunk(b"IEND", b""))


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def data_uri(data, mime=PNG_MIME):
    """Image bytes `data` as a `data:<mime>;base64,...` URL, the form an OpenAI `image_url` part carries."""
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))
