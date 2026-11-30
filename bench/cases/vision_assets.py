"""The real photos and screenshots the vision suite sends (VS06-VS11): files in bench/cases/vision_assets/, built
from the maintainer's own images by tools/build_vision_assets.py (metadata stripped, pixels never re-encoded).

Each file is pinned by its sha256, so the expected answers in bench/cases/vision.py are tied to exactly these bytes.
Nothing is read at import: `read` opens a file when a case is first built, and refuses one whose bytes differ."""

import hashlib
import os

from ..utils import UserError

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_assets")

# The EXIF Orientation vs08_mugs_rotated.jpg carries: turn 90 degrees clockwise to display (its pixels are turned
# 90 degrees counter-clockwise), so the photo is upright only where the server applies the tag.
TURNED = 6

# name: (sha256, mime type, width, height); the size is the stored pixel grid (vs08's is before its EXIF rotation)
PINS = {
    "vs06_terminal.png": ("81789fd72c5392dc5093361eb3fd690f9363b08031fc31e720f341697871ecba", "image/png", 2558, 1488),
    "vs07_mugs.jpg": ("f5d2156e1ee5adc15c4189523122997f473a68636eecaef2dee3c1e2f1a308d7", "image/jpeg", 3000, 4000),
    "vs08_mugs_rotated.jpg": ("ff265e2c75f8497f0bfa478fd96cbc25a355b624f3754e81dc4cb19f4e779ed1", "image/jpeg",
                              4000, 3000),
    "vs09_tea_can.jpg": ("5d3bcae06b6a3a5ae67efb337e8747201116b09db9eb9e772d88c3ead831e5e5", "image/jpeg", 1024, 1024),
    "vs10_preferences.png": ("f641f06cea0f3d22d8d7dd9dfcf007579cb614277e39822e6e4ffa388f5f4abd", "image/png",
                             1540, 1030),
    "vs11_sign.jpg": ("36bf8914f54016d132b4b213ae4589cd490f3e1791a5997441bc13ed6e49e06e", "image/jpeg", 1024, 1024),
}


def read(name):
    """The bytes of asset `name`; UserError when the file is missing or is not the pinned one."""
    sha256 = PINS[name][0]
    path = os.path.join(ASSETS_DIR, name)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise UserError("vision asset %s cannot be read (%s)" % (name, e.strerror or e)) from e
    if hashlib.sha256(data).hexdigest() != sha256:
        raise UserError("vision asset %s is not the pinned file (sha256 differs); rebuild it with "
                        "tools/build_vision_assets.py" % name)
    return data
