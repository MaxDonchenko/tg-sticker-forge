"""Offline checks that need no photos, no Vision and no AI: python -m unittest"""
import gzip
import json
import unittest

import numpy as np
from PIL import Image, ImageDraw

from stickerforge import render, tgs
from stickerforge.config import STATIC_MAX_BYTES, TGS_MAX_BYTES


def synthetic_sticker() -> Image.Image:
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((120, 140, 392, 440), fill=(120, 120, 130, 255))          # body
    d.ellipse((170, 70, 342, 230), fill=(140, 140, 150, 255))           # head
    d.polygon([(180, 110), (200, 30), (240, 90)], fill=(140, 140, 150, 255))
    d.polygon([(332, 110), (312, 30), (272, 90)], fill=(140, 140, 150, 255))
    d.ellipse((210, 130, 235, 155), fill=(200, 220, 60, 255))
    d.ellipse((277, 130, 302, 155), fill=(200, 220, 60, 255))
    d.ellipse((230, 260, 282, 300), fill=(255, 255, 255, 255))
    return img


class OfflineTests(unittest.TestCase):
    def test_outline_keeps_canvas_and_adds_stroke(self):
        arr = np.array(synthetic_sticker())
        out = render.add_outline(arr)
        self.assertEqual(out.shape, (512, 512, 4))
        self.assertGreater((out[..., 3] > 128).sum(), (arr[..., 3] > 128).sum())

    def test_png_size_limit(self, tmp="/tmp/_sf_test.png"):
        from pathlib import Path
        noise = (np.random.default_rng(0).random((512, 512, 4)) * 255).astype(np.uint8)
        noise[..., 3] = 255
        size = render.save_png_under_limit(Image.fromarray(noise, "RGBA"), Path(tmp))
        self.assertLessEqual(size, STATIC_MAX_BYTES)

    def test_tgs_is_valid_vector_lottie(self):
        for kind in ("bounce", "wiggle", "pulse", "shake", "float", "peek", "spin"):
            anim, data, _ = tgs.make_tgs(synthetic_sticker(), kind, "t")
            self.assertEqual(tgs.validate(anim, data), [], kind)
            self.assertLessEqual(len(data), TGS_MAX_BYTES)
            doc = json.loads(gzip.decompress(data))
            self.assertEqual((doc["w"], doc["h"], doc["fr"], doc["tgs"]), (512, 512, 60, 1))
            frame = tgs.render_frame(doc, 30, 128)
            self.assertGreater(np.array(frame)[..., 3].max(), 0)


if __name__ == "__main__":
    unittest.main()
