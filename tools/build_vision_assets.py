#!/usr/bin/env python3
"""Build bench/cases/vision_assets/, the real photos and screenshots of the vision suite (VS06-VS11), from the
maintainer's raw images.

    python tools/build_vision_assets.py [--source-dir sources/vision] [-o bench/cases/vision_assets]

Every asset is its source with the metadata taken out, byte for byte otherwise: the pixel data is never decoded or
re-encoded, only segments (JPEG) and chunks (PNG) are dropped, and for VS08 one minimal EXIF segment is added.
- JPEG: SOI, DQT, SOF, DHT, DRI, DAC, SOS with its scan data, EOI and a JFIF APP0 stay; every other APPn (EXIF, XMP,
  ICC, maker notes) and every COM goes. A marker outside that list is refused, not guessed.
- PNG: IHDR, PLTE, tRNS, IDAT, IEND and the colour chunks sRGB, gAMA, iCCP stay; every other chunk (tEXt, iTXt, zTXt,
  eXIf, tIME, pHYs, ...) goes. An unknown critical chunk is refused.
- vs08_mugs_rotated.jpg: the photo of vs07 with its pixels turned 90 degrees counter-clockwise, plus an APP1 that
  carries only Orientation = 6 (turn 90 degrees clockwise to display), so a server that applies EXIF shows it upright.
The same inputs give the same bytes on every run; the tool prints each output's sha256, which
bench/cases/vision_assets.py pins. The sources (the maintainer's own images) stay in the gitignored sources/vision/.
"""

import argparse
import hashlib
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.cases.vision_assets import ASSETS_DIR, TURNED  # noqa: E402 sys.path is set above

DEFAULT_SOURCE_DIR = os.path.join(ROOT, "sources", "vision")

# (output name, source file, EXIF orientation to add or None), in case order
SOURCES = (
    ("vs06_terminal.png", "1.png", None),
    ("vs07_mugs.jpg", "2-fixed.jpg", None),
    ("vs08_mugs_rotated.jpg", "2-rotated-ccw.jpg", TURNED),
    ("vs09_tea_can.jpg", "3.jpg", None),
    ("vs10_preferences.png", "4.png", None),
    ("vs11_sign.jpg", "5.jpg", None),
)

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SOI, EOI, SOS, APP0, APP1, COM = 0xD8, 0xD9, 0xDA, 0xE0, 0xE1, 0xFE
# segments a decoder needs: DQT, DHT, DRI, DAC and every SOFn (0xC4, 0xC8 and 0xCC are not SOFs)
JPEG_KEEP = {0xDB, 0xC4, 0xDD, 0xCC} | {m for m in range(0xC0, 0xD0) if m not in (0xC4, 0xC8, 0xCC)}
PNG_KEEP = {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND", b"sRGB", b"gAMA", b"iCCP"}
EXIF_HEADER = b"Exif\x00\x00"
ORIENTATION_TAG = 0x0112
SHORT = 3


def jpeg_segments(data):
    """[(marker, bytes)] of a JPEG, in file order: each segment whole (marker and length included), an SOS together
    with the entropy-coded data after it, SOI and EOI as two bytes. ValueError for anything that is not a JPEG or
    does not parse."""
    if not data.startswith(JPEG_MAGIC):
        raise ValueError("not a JPEG (no FF D8 FF at the start)")
    out, i = [(SOI, data[:2])], 2
    while i < len(data):
        if data[i] != 0xFF or i + 1 >= len(data):
            raise ValueError("no marker at byte %d" % i)
        marker = data[i + 1]
        if marker == 0xFF:  # a fill byte before a marker
            i += 1
            continue
        if marker == EOI:
            out.append((EOI, data[i:i + 2]))
            if i + 2 != len(data):
                raise ValueError("%d bytes after EOI" % (len(data) - i - 2))
            return out
        if i + 4 > len(data):
            raise ValueError("segment %02X cut short at byte %d" % (marker, i))
        end = i + 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker == SOS:
            end = _scan_end(data, end)
        if end > len(data):
            raise ValueError("segment %02X runs past the end" % marker)
        out.append((marker, data[i:end]))
        i = end
    raise ValueError("no EOI")


def _scan_end(data, i):
    """Where the entropy-coded data that starts at `i` ends: the first marker that is not a stuffed 00 or an RSTn."""
    while True:
        i = data.find(b"\xff", i)
        if i < 0 or i + 1 >= len(data):
            raise ValueError("scan data runs to the end")
        nxt = data[i + 1]
        if nxt == 0x00 or 0xD0 <= nxt <= 0xD7 or nxt == 0xFF:
            i += 1 if nxt == 0xFF else 2
            continue
        return i


def _is_jfif(marker, segment):
    return marker == APP0 and segment[4:9] == b"JFIF\x00"


def strip_jpeg(data):
    """`data` with every metadata segment dropped (see the module docstring); the scans are copied as they are."""
    kept = []
    for marker, segment in jpeg_segments(data):
        if marker in (SOI, EOI, SOS) or marker in JPEG_KEEP or _is_jfif(marker, segment):
            kept.append(segment)
        elif not (0xE0 <= marker <= 0xEF or marker == COM):
            raise ValueError("JPEG marker %02X is not one this tool knows how to keep or drop" % marker)
    return b"".join(kept)


def exif_segment(orientation):
    """A whole APP1 segment of EXIF that says only `Orientation = orientation`: a big-endian TIFF header and one IFD0
    with one SHORT entry, no next IFD."""
    tiff = (b"MM\x00\x2a" + struct.pack(">I", 8) + struct.pack(">H", 1)
            + struct.pack(">HHIHH", ORIENTATION_TAG, SHORT, 1, orientation, 0) + struct.pack(">I", 0))
    body = EXIF_HEADER + tiff
    return struct.pack(">BBH", 0xFF, APP1, len(body) + 2) + body


def add_exif_orientation(data, orientation):
    """A metadata-free JPEG with `exif_segment(orientation)` put after its JFIF APP0 (after SOI when it has none)."""
    segments = jpeg_segments(data)
    at = 2 if len(segments) > 1 and _is_jfif(*segments[1]) else 1
    return b"".join(s for _, s in segments[:at]) + exif_segment(orientation) + b"".join(s for _, s in segments[at:])


def exif_entries(data):
    """[(tag, type, count, first value)] of IFD0 of a JPEG's EXIF APP1 ([] when it has none): what a server that
    applies EXIF reads. ValueError for an EXIF block that does not parse."""
    for marker, segment in jpeg_segments(data):
        if marker != APP1 or segment[4:10] != EXIF_HEADER:
            continue
        try:
            return _ifd0(segment[10:])
        except struct.error as e:
            raise ValueError("EXIF cut short: %s" % e) from e
    return []


def _ifd0(tiff):
    order = {b"MM": ">", b"II": "<"}.get(tiff[:2])
    if order is None or struct.unpack(order + "H", tiff[2:4])[0] != 0x2A:
        raise ValueError("EXIF without a TIFF header")
    ifd = struct.unpack(order + "I", tiff[4:8])[0]
    (n,) = struct.unpack(order + "H", tiff[ifd:ifd + 2])
    entries = []
    for k in range(n):
        at = ifd + 2 + 12 * k
        tag, kind, count, value = struct.unpack(order + "HHIH", tiff[at:at + 10])
        entries.append((tag, kind, count, value))
    return entries


def exif_orientation(data):
    """The EXIF Orientation of a JPEG (1 to 8), or None when it carries none."""
    return next((value for tag, kind, _, value in exif_entries(data) if tag == ORIENTATION_TAG and kind == SHORT),
                None)


def png_chunks(data):
    """[(type, bytes)] of a PNG after its signature, each chunk whole (length, type, data and CRC)."""
    if not data.startswith(PNG_MAGIC):
        raise ValueError("not a PNG (no PNG signature at the start)")
    out, i = [], len(PNG_MAGIC)
    while i < len(data):
        if i + 12 > len(data):
            raise ValueError("chunk cut short at byte %d" % i)
        end = i + 12 + struct.unpack(">I", data[i:i + 4])[0]
        if end > len(data):
            raise ValueError("chunk runs past the end at byte %d" % i)
        out.append((data[i + 4:i + 8], data[i:end]))
        i = end
    if not out or out[-1][0] != b"IEND":
        raise ValueError("no IEND at the end")
    return out


def strip_png(data):
    """`data` with every chunk outside PNG_KEEP dropped; the kept chunks are copied as they are."""
    kept = []
    for kind, chunk in png_chunks(data):
        if kind in PNG_KEEP:
            kept.append(chunk)
        elif kind[:1].isupper():  # a critical chunk a decoder cannot skip
            raise ValueError("critical PNG chunk %s is not one this tool knows" % kind.decode("latin-1"))
    return PNG_MAGIC + b"".join(kept)


def build(data, orientation=None):
    """The asset made of one source file's bytes: stripped, and given `orientation` when it is not None."""
    if data.startswith(PNG_MAGIC):
        if orientation is not None:
            raise ValueError("an EXIF orientation goes into a JPEG only")
        return strip_png(data)
    if data.startswith(JPEG_MAGIC):
        out = strip_jpeg(data)
        return out if orientation is None else add_exif_orientation(out, orientation)
    raise ValueError("neither a JPEG nor a PNG")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source-dir", default=DEFAULT_SOURCE_DIR)
    ap.add_argument("-o", "--out-dir", default=ASSETS_DIR)
    args = ap.parse_args(argv)
    built = []
    for name, source, orientation in SOURCES:
        path = os.path.join(args.source_dir, source)
        try:
            with open(path, "rb") as f:
                built.append((name, build(f.read(), orientation)))
        except (OSError, ValueError) as e:
            print("error: %s: %s" % (path, e), file=sys.stderr)
            return 2
    os.makedirs(args.out_dir, exist_ok=True)
    for name, data in built:
        with open(os.path.join(args.out_dir, name), "wb") as f:
            f.write(data)
        print("%s  %s  %d bytes" % (hashlib.sha256(data).hexdigest(), name, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
