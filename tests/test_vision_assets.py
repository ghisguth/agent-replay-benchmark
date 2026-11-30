"""The real images of the vision suite (bench/cases/vision_assets/) and their builder (tools/build_vision_assets.py):
pins, no metadata left, the one EXIF tag of VS08, and a deterministic byte-level build. Never needs sources/."""

import contextlib
import hashlib
import io
import os
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)

from bench.cases import vision_assets  # noqa: E402 sys.path is set up above
from bench.cases.vision_img import Canvas  # noqa: E402 sys.path is set up above
from bench.utils import UserError  # noqa: E402 sys.path is set up above
from tools import build_vision_assets as bva  # noqa: E402 sys.path is set up above

NAMES = ["vs06_terminal.png", "vs07_mugs.jpg", "vs08_mugs_rotated.jpg", "vs09_tea_can.jpg", "vs10_preferences.png",
         "vs11_sign.jpg"]
# EXIF/TIFF tags that would say who, where or with what: Make, Model, DateTime, DateTimeOriginal, GPS IFD, Exif IFD
TELLING_TAGS = {0x010F, 0x0110, 0x0132, 0x9003, 0x8825, 0x8769}


def asset(name):
    with open(os.path.join(vision_assets.ASSETS_DIR, name), "rb") as f:
        return f.read()


def seg(marker, body):
    return struct.pack(">BBH", 0xFF, marker, len(body) + 2) + body


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def tiff_ifd(entries):
    """A big-endian TIFF with one IFD0 of (tag, value) SHORT entries."""
    body = b"".join(struct.pack(">HHIHH", tag, 3, 1, value, 0) for tag, value in entries)
    return b"MM\x00\x2a" + struct.pack(">IH", 8, len(entries)) + body + struct.pack(">I", 0)


JFIF = seg(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
DQT = seg(0xDB, b"\x00" + bytes(range(64)))
SOF0 = seg(0xC0, b"\x08\x00\x10\x00\x10\x01\x01\x11\x00")
DHT = seg(0xC4, b"\x00" + b"\x01" + b"\x00" * 15 + b"\x00")
DRI = seg(0xDD, b"\x00\x04")
SOS = seg(0xDA, b"\x01\x01\x00\x00\x3f\x00")
SCAN = b"\x12\xff\x00\x34\xff\xd0\x56\xff\xff\xd1\x78"  # a stuffed FF00, two restart markers, a fill byte
CLEAN_JPEG = b"\xff\xd8" + JFIF + DQT + SOF0 + DHT + DRI + SOS + SCAN + b"\xff\xd9"


def tagged_jpeg():
    """CLEAN_JPEG with the metadata a phone writes: EXIF with Make and GPS, XMP, an ICC APP2 and a comment."""
    exif = seg(0xE1, b"Exif\x00\x00" + tiff_ifd([(0x010F, 1), (0x0112, 1), (0x8825, 26)]))
    xmp = seg(0xE1, b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta/>")
    icc = seg(0xE2, b"ICC_PROFILE\x00\x01\x01" + b"\x00" * 16)
    com = seg(0xFE, b"taken by someone")
    return (b"\xff\xd8" + JFIF + exif + xmp + DQT + icc + SOF0 + DHT + com + DRI + SOS + SCAN + b"\xff\xd9")


def tagged_png():
    """A drawn PNG with sRGB, iCCP and the text, time, EXIF and density chunks a screenshot carries."""
    png = Canvas(4, 3, (10, 20, 30)).png()
    head, rest = png[:33], png[33:]  # signature and IHDR, then IDAT and IEND
    extra = (png_chunk(b"sRGB", b"\x00") + png_chunk(b"iCCP", b"Display\x00\x00" + zlib.compress(b"profile"))
             + png_chunk(b"tEXt", b"Author\x00someone") + png_chunk(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00x")
             + png_chunk(b"zTXt", b"Comment\x00\x00" + zlib.compress(b"c"))
             + png_chunk(b"eXIf", tiff_ifd([(0x010F, 1)]))
             + png_chunk(b"tIME", b"\x07\xea\x0b\x1e\x0c\x00\x00") + png_chunk(b"pHYs", b"\x00" * 9))
    return head + extra + rest, png


class Shipped(unittest.TestCase):
    def test_every_asset_matches_its_pin_and_its_size(self):
        self.assertEqual(sorted(vision_assets.PINS), sorted(NAMES))
        for name in NAMES:
            data = asset(name)
            sha256, mime, width, height = vision_assets.PINS[name]
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha256, name)
            self.assertEqual(vision_assets.read(name), data, name)
            if mime == "image/png":
                self.assertEqual(struct.unpack(">II", data[16:24]), (width, height), name)
            else:
                sof = next(s for m, s in bva.jpeg_segments(data) if 0xC0 <= m <= 0xC2)
                self.assertEqual(struct.unpack(">HH", sof[5:9])[::-1], (width, height), name)

    def test_no_asset_carries_metadata(self):
        for name in NAMES:
            data = asset(name)
            if name.endswith(".png"):
                kinds = {k for k, _ in bva.png_chunks(data)}
                self.assertLessEqual(kinds, bva.PNG_KEEP, name)
                self.assertEqual(kinds & {b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"tIME"}, set(), name)
                continue
            markers = [m for m, s in bva.jpeg_segments(data)]
            self.assertNotIn(0xFE, markers, name)
            app = [(m, s[4:10]) for m, s in bva.jpeg_segments(data) if 0xE0 <= m <= 0xEF]
            allowed = [(0xE0, b"JFIF\x00\x01")] + ([(0xE1, b"Exif\x00\x00")] if name == "vs08_mugs_rotated.jpg" else [])
            self.assertEqual(app, allowed, name)
            self.assertEqual({t for t, *_ in bva.exif_entries(data)} & TELLING_TAGS, set(), name)

    def test_vs08_says_orientation_6_and_nothing_else(self):
        data = asset("vs08_mugs_rotated.jpg")
        self.assertEqual(bva.exif_entries(data), [(0x0112, 3, 1, 6)])
        self.assertEqual(bva.exif_orientation(data), vision_assets.TURNED)
        self.assertEqual(vision_assets.TURNED, 6)
        app1 = [s for m, s in bva.jpeg_segments(data) if m == 0xE1]
        self.assertEqual(app1, [bva.exif_segment(6)])
        self.assertEqual(len(app1[0]), 36)  # marker, length, "Exif\0\0", TIFF header, one entry, no next IFD
        self.assertEqual(bva.strip_jpeg(data), data.replace(app1[0], b""))  # the tag is the only thing added
        self.assertIsNone(bva.exif_orientation(bva.strip_jpeg(data)))

    def test_a_second_entry_or_another_orientation_is_seen(self):
        two = CLEAN_JPEG[:2] + seg(0xE1, b"Exif\x00\x00" + tiff_ifd([(0x0112, 6), (0x010F, 1)])) + CLEAN_JPEG[2:]
        self.assertEqual(bva.exif_entries(two), [(0x0112, 3, 1, 6), (0x010F, 3, 1, 1)])
        self.assertNotEqual(bva.exif_entries(two), bva.exif_entries(asset("vs08_mugs_rotated.jpg")))
        self.assertEqual(bva.exif_orientation(bva.add_exif_orientation(CLEAN_JPEG, 3)), 3)
        little = CLEAN_JPEG[:2] + seg(0xE1, b"Exif\x00\x00II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01"
                                           b"\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00\x00") + CLEAN_JPEG[2:]
        self.assertEqual(bva.exif_orientation(little), 8)
        cut = CLEAN_JPEG[:2] + seg(0xE1, b"Exif\x00\x00MM\x00\x2a\x00\x00\x00\x08\x00\x05") + CLEAN_JPEG[2:]
        with self.assertRaisesRegex(ValueError, "EXIF cut short"):
            bva.exif_entries(cut)

    def test_a_changed_or_missing_file_is_refused_with_one_error(self):
        with tempfile.TemporaryDirectory() as d:
            for name in NAMES:
                shutil.copy(os.path.join(vision_assets.ASSETS_DIR, name), d)
            with open(os.path.join(d, "vs09_tea_can.jpg"), "r+b") as f:
                f.seek(1000)
                f.write(b"\x00")
            os.remove(os.path.join(d, "vs11_sign.jpg"))
            with mock.patch.object(vision_assets, "ASSETS_DIR", d):
                self.assertEqual(vision_assets.read("vs07_mugs.jpg"), asset("vs07_mugs.jpg"))
                with self.assertRaisesRegex(UserError, r"^vision asset vs09_tea_can.jpg is not the pinned file "
                                                       r"\(sha256 differs\); rebuild it with tools/build_vision"):
                    vision_assets.read("vs09_tea_can.jpg")
                with self.assertRaisesRegex(UserError, r"^vision asset vs11_sign.jpg cannot be read \("):
                    vision_assets.read("vs11_sign.jpg")


class Builder(unittest.TestCase):
    def test_jpeg_metadata_goes_and_everything_else_stays_byte_for_byte(self):
        self.assertEqual(bva.strip_jpeg(tagged_jpeg()), CLEAN_JPEG)
        self.assertEqual(bva.strip_jpeg(CLEAN_JPEG), CLEAN_JPEG)
        no_jfif = b"\xff\xd8" + DQT + SOF0 + DHT + SOS + SCAN + b"\xff\xd9"
        self.assertEqual(bva.add_exif_orientation(no_jfif, 6), b"\xff\xd8" + bva.exif_segment(6) + no_jfif[2:])
        self.assertEqual(bva.add_exif_orientation(CLEAN_JPEG, 6),
                         b"\xff\xd8" + JFIF + bva.exif_segment(6) + CLEAN_JPEG[2 + len(JFIF):])

    def test_png_metadata_goes_and_the_pixels_stay(self):
        tagged, plain = tagged_png()
        out = bva.strip_png(tagged)
        self.assertEqual([k for k, _ in bva.png_chunks(out)], [b"IHDR", b"sRGB", b"iCCP", b"IDAT", b"IEND"])
        self.assertEqual(out.replace(png_chunk(b"sRGB", b"\x00"), b"").replace(
            png_chunk(b"iCCP", b"Display\x00\x00" + zlib.compress(b"profile")), b""), plain)

    def test_unknown_or_broken_input_is_refused(self):
        cases = ((b"GIF89a....", "neither a JPEG nor a PNG"),
                 (CLEAN_JPEG[:-2], "scan data runs to the end"),
                 (CLEAN_JPEG + b"x", "1 bytes after EOI"),
                 (CLEAN_JPEG[:2] + seg(0xF0, b"x") + CLEAN_JPEG[2:], "JPEG marker F0 is not one"),
                 (tagged_png()[1][:-12], "no IEND at the end"),
                 (tagged_png()[1][:33] + png_chunk(b"XYZW", b"") + tagged_png()[1][33:], "critical PNG chunk XYZW"))
        for data, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                bva.build(data)
        with self.assertRaisesRegex(ValueError, "into a JPEG only"):
            bva.build(tagged_png()[1], 6)

    def test_two_runs_write_the_same_bytes_and_print_their_sha256(self):
        tagged, _ = tagged_png()
        sources = {"1.png": tagged, "2-fixed.jpg": tagged_jpeg(), "2-rotated-ccw.jpg": tagged_jpeg(),
                   "3.jpg": CLEAN_JPEG, "4.png": tagged, "5.jpg": tagged_jpeg()}
        with tempfile.TemporaryDirectory() as d:
            src, outs = os.path.join(d, "src"), []
            os.makedirs(src)
            for name, data in sources.items():
                with open(os.path.join(src, name), "wb") as f:
                    f.write(data)
            for run in ("a", "b"):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(bva.main(["--source-dir", src, "-o", os.path.join(d, run)]), 0)
                files = {}
                for name in NAMES:
                    with open(os.path.join(d, run, name), "rb") as f:
                        files[name] = f.read()
                outs.append((files, out.getvalue()))
            self.assertEqual(outs[0], outs[1])
            files, printed = outs[0]
            self.assertEqual(printed.splitlines(), ["%s  %s  %d bytes" % (hashlib.sha256(files[n]).hexdigest(), n,
                                                                          len(files[n])) for n in NAMES])
            self.assertEqual(files["vs08_mugs_rotated.jpg"], bva.add_exif_orientation(CLEAN_JPEG, 6))
            self.assertEqual(files["vs07_mugs.jpg"], CLEAN_JPEG)

    def test_a_missing_source_is_one_error_line_and_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(bva.main(["--source-dir", d, "-o", os.path.join(d, "out")]), 2)
            self.assertRegex(err.getvalue(), r"^error: .*1\.png: \[Errno 2\]")
            self.assertEqual(len(err.getvalue().splitlines()), 1)
            self.assertFalse(os.path.exists(os.path.join(d, "out")))


if __name__ == "__main__":
    unittest.main()
