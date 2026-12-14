"""The image -> profile reader (experiments/image_profile/reader.py): any picture file is turned into the model's input, bad files
are refused with a plain message, and the stored weights give 73 outputs that match the model card. The tagger is not loaded."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "image_profile"))
import reader as R  # noqa: E402


def _file(im: Image.Image, fmt: str, **kw) -> bytes:
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def _picture(w: int, h: int) -> Image.Image:
    a = np.zeros((h, w, 3), np.uint8)
    a[: h // 2] = (200, 30, 30)  # top half red
    a[h // 2:] = (30, 30, 200)
    return Image.fromarray(a)


@pytest.mark.parametrize("size", [(1, 1), (24, 32), (448, 448), (6000, 300), (300, 6000), (5000, 7000)])
def test_any_size_becomes_the_model_input(size):
    im = R.open_picture(_file(_picture(*size), "PNG"))
    assert im.size == size and im.mode == "RGB"
    x = R.to_input(im)
    assert x.shape == (3, R.SIZE, R.SIZE) and x.dtype == np.float32 and -1.0 <= x.min() and x.max() <= 1.0


def test_long_picture_is_padded_with_white_not_stretched():
    x = R.to_input(R.open_picture(_file(_picture(2000, 200), "PNG")))
    assert np.allclose(x[:, 0, :], 1.0) and np.allclose(x[:, -1, :], 1.0)  # white bands above and below
    assert x[2, R.SIZE // 2 - 10, R.SIZE // 2] > 0.4  # red (channel order is BGR) just above the middle


def test_modes_and_formats():
    base = _picture(60, 80)
    rgba = base.convert("RGBA")
    rgba.putalpha(0)  # fully transparent -> white
    assert np.asarray(R.open_picture(_file(rgba, "PNG"))).min() == 255
    grey16 = Image.fromarray((np.asarray(base.convert("L")).astype(np.uint16) * 257))
    for data in (_file(base.convert("P"), "GIF"), _file(base.convert("CMYK"), "JPEG"), _file(grey16, "PNG"), _file(base, "WEBP"),
                 _file(base, "BMP"), _file(base, "TIFF"), _file(base.convert("L"), "PNG")):
        im = R.open_picture(data)
        assert im.mode == "RGB" and im.size == (60, 80)


def test_phone_rotation_is_applied():
    base = _picture(60, 80)
    ex = base.getexif()
    ex[0x0112] = 6  # stored rotated; shown upright after a quarter turn
    im = R.open_picture(_file(base.rotate(90, expand=True), "JPEG", exif=ex.tobytes(), quality=95))
    assert im.size == (60, 80) and np.asarray(im)[5, 30, 0] > 150  # red on top again


@pytest.mark.parametrize("data", [b"", b"hello", _file(_picture(300, 300), "JPEG")[:400]])
def test_bad_files_are_refused(data):
    with pytest.raises(R.PictureError):
        R.open_picture(data)


def test_weights_match_the_model_card():
    if not (R.WEIGHTS / "reader.safetensors").exists():
        pytest.skip("weights not present")
    h = R.Head()
    assert len(h.names) == 73 == len(h.card["facets"]) * 2 + len(h.card["dere_types"]) + 1
    P = h(np.random.default_rng(0).normal(size=(4, 1024)).astype(np.float32))
    assert P.shape == (4, 73) and (P > 0).all() and (P < 1).all()
    d = h.describe(P[0])
    assert len(d["archetypes"]) == 16 and len(d["personality"]) == 28 and 0 <= d["loli"]["p"] <= 1
    assert all(0 <= a["rank"] <= 1 for a in d["archetypes"]) and all(-1 <= f["value"] <= 1 for f in d["personality"])
